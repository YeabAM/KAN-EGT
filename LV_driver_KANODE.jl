using Random, Lux, LinearAlgebra
using NNlib, ConcreteStructs, WeightInitializers, ChainRulesCore
using ComponentArrays
using BenchmarkTools
using OrdinaryDiffEq, Plots, DiffEqFlux, ForwardDiff
using Flux: Adam, mae, update!
using Flux
using Optimisers
using MAT
using Plots
using ProgressBars
using Zygote: gradient as Zgrad
using Statistics: quantile, median
#is_restart will load from the previously saved checkpoint
 #this is useful for power interruptions
 #also, pruning occurs upon restart, not during the training loop.
#is_pruning, while is_restart is true and there is a load-able checkpoint,
#will prune the loaded network before resuming training.
is_restart=false
is_prune=false
sparse_on=1 #set this to 1 and see reg_loss() and prune() functions if sparsity is desired

# Directories
dir         = @__DIR__
dir         = dir*"/"
cd(dir)
fname       = "LV_kanode"
add_path    = "results_LV/"
figpath=dir*add_path*"figs"
ckptpath=dir*add_path*"checkpoints"
mkpath(figpath)
mkpath(ckptpath)
mkpath(dir*add_path*"figs/training")

# Load the KAN package from https://github.com/vpuri3/KolmogorovArnold.jl
include("src/KolmogorovArnold.jl")
using .KolmogorovArnold
import .KolmogorovArnold: rbf, tanh_fast, KDense
#load the activation function getter (written for this project, see the corresponding script):
include("Activation_getter.jl")


#define LV
function lotka!(du, u, p, t)
    α, β, γ, δ = p
    du[1] = α * u[1] - β * u[2] * u[1]
    du[2] = γ * u[1] * u[2] - δ * u[2]
end

#define logistic growth for two interacting species
function logistic!(dX, X0, p, t)
    xS, xR = X0
    rS, rR, K, aSS, aSR, aRR, aRS, treatment_sens = p
    dX[1] = rS * X0[1] * (1 - ((aSS * X0[1] + aSR * X0[2]) / 1)) # - treatment_sens * X0[1]
    dX[2] = rR * X0[2] * (1 - ((aRS * X0[1] + aRR * X0[2]) / 1))
end

function prune(p, kan_curr, layer_width, grid_size, pM_axis, theta=5e-1)
    #pruning function used to sparsify KAN-ODEs (i.e. delete negligible connections)
    #theta corresponds to gamma_pr in the manuscript (value of 1e-2)
    #not optimized - only runs a few times per training cycle, so extreme efficiency is not important
    #make sure to turn regularization on (sparse_on=1 above) before pruning, otherwise it's unlikely anything will prune bc the KAN is not sparse
    print("Theta value: ", theta, "\n")
    #load current save
    load_file=dir*add_path*"checkpoints/"*fname*"_results.mat"
    p_list_=matread(load_file)["p_list"]
    p_list=[]
    for j = 1:size(p_list_,1)
        append!(p_list, [p_list_[j, :, 1]])
    end
    p=p_list_[end, :, 1]
    l=matread(load_file)["loss"]
    l_test=matread(load_file)["loss_test"]


    pM_= ComponentArray(p,pM_axis)
    pM_new = [pM_.layer_1, pM_.layer_2]
    #this calls the code from Activation_getter.jl to compute the individual activation function values (rather than the matrix multiplied outputs):
    activations_x, activations_y, activations_second=activation_getter(pM_, pM_new, kan_curr, grid_size)

    # === Diagnostic block: measure node activation magnitudes ===
    input_scores = [
        max(
            maximum(abs.(activations_x[i, :])),
            maximum(abs.(activations_y[i, :]))
        ) for i in 1:layer_width
    ]

    output_scores = [
        maximum(abs.(activations_second[(i-1)*2+1:(i-1)*2+2, :]))
        for i in 1:layer_width
    ]

    # node_scores = [min(input_scores[i], output_scores[i]) for i in 1:layer_width]

    # # Print summary stats to understand scale
    # println("\n--- Node activation strength summary ---")
    # println("Min node score: ", minimum(node_scores))
    # println("Median node score: ", quantile(node_scores, 0.5))
    # println("90th percentile: ", quantile(node_scores, 0.9))
    # println("Max node score: ", maximum(node_scores))
    # println("------------------------------------------------")


    # for θ in [1e-3, 5e-3, 1e-2, 5e-2, 0.1, 0.2, 0.3, 0.4, 0.5, 1.0]
    # n_keep = sum(node_scores .> θ)
    # println("θ=", θ, " -> keep ", n_keep, " nodes")
    # end


    nodes_to_eval=1:layer_width
    nodes_to_keep=[]
    for i in nodes_to_eval
        input_score=maximum([maximum(abs.(activations_x[i, :])), maximum(abs.(activations_y[i, :]))])
        output_score=maximum(maximum(abs.(activations_second[(i-1)*2+1:(i-1)*2+2, :])))
        if minimum([input_score, output_score])>theta
            append!(nodes_to_keep, i)
        end
    end

    if length(nodes_to_keep) == 0
        # Always keep at least one node (e.g., the one with the highest score)
        scores = [minimum([maximum(abs.(activations_x[i, :])), maximum(abs.(activations_y[i, :])),
                           maximum(maximum(abs.(activations_second[(i-1)*2+1:(i-1)*2+2, :])))]) for i in 1:layer_width]
        best_node = argmax(scores)
        nodes_to_keep = [best_node]
        println("Warning: All nodes pruned, keeping node $best_node to avoid empty layer.")
    end


    ##re-initialize KAN, but with the smaller size

    layer_width=length(nodes_to_keep)
    kan1 = Lux.Chain(
        KDense(2, layer_width, grid_size; use_base_act = true, basis_func, normalizer),
        # KDense(layer_width, layer_width, grid_size; use_base_act = true, basis_func, normalizer),
        KDense(layer_width, 2, grid_size; use_base_act = true, basis_func, normalizer),
    )

    ##and save only those parameters into it
    pm1c=pM.layer_1.C[nodes_to_keep, :]
    pm1w=pM.layer_1.W[nodes_to_keep, :]
    pm2c=zeros(2, grid_size*layer_width)
    count=0
    for i in nodes_to_keep
        count+=1
        pm2c[:, (count-1)*grid_size+1:count*grid_size]=pM.layer_2.C[:, (i-1)*grid_size+1:i*grid_size]
    end
    pm2w=pM.layer_2.C[:, nodes_to_keep]

    pM_new=(layer_1=(C=pm1c, W=pm1w), layer_2=(C=pm2c, W=pm2w))
    return pM_new, kan1, layer_width
end

#data generation parameters for LV
timestep=0.1
n_plot_save=1000
rng = Random.default_rng()
Random.seed!(rng, 0)
tspan = (0.0, 14)
tspan_train=(0.0, 3.5)
u0 = [1, 1]
p_ = Float32[1.5, 1, 1, 3]
prob = ODEProblem(lotka!, u0, tspan, p_)
learn_rate = 5e-4

#generate training data, split into train/test
solution = solve(prob, Tsit5(), abstol = 1e-12, reltol = 1e-12, saveat = timestep)
end_index=Int64(floor(length(solution.t)*tspan_train[2]/tspan[2]))
t = solution.t #full dataset
t_train=t[1:end_index] #training cut
X = Array(solution)
Xn = deepcopy(X)


basis_func = rbf      # rbf, rswaf
normalizer = tanh_fast #tanh_fast # sigmoid(_fast), tanh(_fast), softsign

# Define KAN-ODEs
###layer_width and grid_size can be modified here to replicate the testing in section A2 of the manuscript

num_layers=2 #defined just to save into .mat for plotting
layer_width=20
grid_size=10
kan1 = Lux.Chain(
    KDense(2, layer_width, grid_size; use_base_act = true, basis_func, normalizer),
    # KDense(layer_width, layer_width, grid_size; use_base_act = true, basis_func, normalizer),
    KDense(layer_width, 2, grid_size; use_base_act = true, basis_func, normalizer),
)
pM , stM  = Lux.setup(rng, kan1)
pM_axis = getaxes(ComponentArray(pM))
#Can restart from a previous training result, with is_restart defined as true above
if is_restart==true
    # load_file=dir*add_path*"checkpoints/"*fname*"_results.mat"
    if is_prune
        # Pruning now — so load the UNPRUNED checkpoint
        load_file = dir*add_path*"checkpoints/"*fname*"_results.mat"
        println("Loading UNPRUNED model for pruning.")
    else
        # Just restarting training — so load the last PRUNED checkpoint
        load_file = dir*add_path*"checkpoints/"*fname*"_pruned_results.mat"
        println("Loading PRUNED model for continued training.")
    end

    # Fallback if file doesn’t exist
    if !isfile(load_file)
        @warn "Checkpoint not found at $(load_file). Attempting fallback..."
        load_file = dir*add_path*"checkpoints/"*fname*"_results.mat"
    end
    print("Loading from file: ", load_file, "\n")
    p_list_=matread(load_file)["p_list"]
    p_list=[]
    for j = 1:size(p_list_,1)
        append!(p_list, [p_list_[j, :, 1]])
    end
    p=ComponentArray(p_list_[end, :, 1], pM_axis)  # Convert loaded array to ComponentArray
    l=matread(load_file)["loss"]
    l_test=matread(load_file)["loss_test"]
else
    l = []
    l_test=[]
    p_list = []
    # Initialize parameters from scratch
    pM_data = getdata(ComponentArray(pM))
    #p = ComponentArray(deepcopy(pM_data), pM_axis) # was
    p = ComponentArray(deepcopy(pM_data) ./ 1e5, pM_axis)
end


###pruning occurs when the code starts running.
###So to prune at epoch=1000, run it once with 1000 epochs
###then restart the driver with is_restart=true, and is_prune=true
###and when re-initializing, the below snippet will run pruning.
if is_prune==true
    global sparse_on = 0 #turn off regularization during pruning
    println("Pruning the network...")
    pM, kan1, layer_width=prune(p, kan1, layer_width, grid_size, pM_axis, 5e-1)
    # Update pM_axis and stM for the new pruned structure
    pM_temp , stM  = Lux.setup(rng, kan1)
    pM_axis = getaxes(ComponentArray(pM_temp))

    # Convert pruned parameters to ComponentArray with new axis
    p = ComponentArray(pM)
    println("Final pruned hidden layer width: ", layer_width)
    # Optionally, print the structure of the pruned model:
    println("Pruned model structure: ", kan1)
end

###########KAN is fully defined. Now, define the KAN ODE wrapped around it.

train_node = NeuralODE(kan1, tspan_train, Tsit5(), saveat = t_train);
train_node_test = NeuralODE(kan1, tspan, Tsit5(), saveat = t); #only difference is the time span
function predict(p)
    Array(train_node(u0, p, stM)[1])
end

#regularization loss (see Eq. 12 in manuscript )
function reg_loss(p, act_reg=1.0, entropy_reg=1.0)
    l1_temp=(abs.(p))
    activation_loss=sum(l1_temp)
    entropy_temp=l1_temp/activation_loss
    entropy_loss=-sum(entropy_temp.*log.(entropy_temp))
    total_reg_loss=activation_loss*act_reg+entropy_loss*entropy_reg
    return total_reg_loss
end

#overall loss
function loss(p)
    loss_temp = mean(abs2, Xn[:, 1:end_index] .- predict(p))
    if sparse_on == 1
        loss_temp += reg_loss(p, learn_rate, 0)
    end
    return loss_temp
end

function predict_test(p)
    Array(train_node_test(u0, p, stM)[1])
end

function loss_train(p)
    mean(abs2, Xn[:, 1:end_index].- predict(ComponentArray(p,pM_axis)))
end
function loss_test(p)
    mean(abs2, Xn .- predict_test(ComponentArray(p,pM_axis)))
end


# TRAINING
du = [0.0; 0.0]
opt = Flux.AdamW(learn_rate)

N_iter = 50000
i_current = 1

# Initialize optimizer state
opt_state = Optimisers.setup(opt, p)

function plot_save(l, l_test, p_list, epoch)
    l_min = minimum(l)
    idx_min = findfirst(x -> x == l_min, l)
    plt=Plots.plot(l, yaxis=:log, label="train", dpi=600)
    plot!(l_test, yaxis=:log, label="test")
    xlabel!("Epoch")
    ylabel!("Loss")
    png(plt, string(figpath, "/loss.png"))
    print("minimum train loss: ")
    print(minimum(l))
    print("          minimum test loss: ")
    print(minimum(l_test))

    p_curr = p_list[end]
    train_node_ = NeuralODE(kan1, tspan, Tsit5(), saveat = timestep); #neural ode
    pred_sol_kan = train_node_(u0, ComponentArray(p_curr,pM_axis), stM)[1]
    pred_sol_true = solve(ODEProblem(lotka!, u0, tspan, p_), Tsit5(), abstol = 1e-12, reltol = 1e-12, saveat = timestep)
    plt=scatter(pred_sol_true, alpha = 0.75)
    plot!(pred_sol_kan)
    vline!([tspan_train[2]], color=:black, label = "train/test split")
    xlabel!("Time [s]")
    ylabel!("x, y")
    png(plt, string(figpath, "/training/results.png"))

    #packaging various quantities, then saving them to a .mat file
    p_list_ = zeros(size(p_list,1),size(p_list[1],1),size(p_list[1],2))
    for j = 1:size(p_list,1)
        p_list_[j,1:length(p_list[j]),:] = p_list[j]
    end
    l_ = zeros(size(p_list,1))
    for j = 1:size(l,1)
        l_[j] = l[j]
    end
    l_test_ = zeros(size(p_list,1))
    for j = 1:size(l,1)
        l_test_[j] = l_test[j]
    end
    # Add suffix based on pruning status
    save_suffix = is_prune ? "_pruned" : ""
    save_filename = dir*add_path*"checkpoints/"*fname*save_suffix*"_results.mat"
    file = matopen(save_filename, "w")
    write(file, "p_list", p_list_)
    write(file, "loss", l_)
    write(file, "loss_test", l_test_)
    write(file, "kan_pred_t", pred_sol_kan.t)
    write(file, "kan_pred_u1", reduce(hcat,pred_sol_kan.u)'[:, 1])
    write(file, "kan_pred_u2", reduce(hcat,pred_sol_kan.u)'[:, 2])
    write(file, "size_KAN", [num_layers, layer_width, grid_size])
    close(file)
end



##Actual training loop:
iters=tqdm(1:N_iter-i_current)
if is_prune
    global patience = 1000
    global N_iter   = 20000
else
    global patience = 2000
    global N_iter   = 50000
end

global best_loss = Inf
global epochs_since_improve = 0
for i in iters
    global i_current
    global p
    global opt_state
    global best_loss
    global epochs_since_improve
    # Compute gradient
    grad = Zgrad(loss, p)[1]

    # Update parameters using Optimisers
    opt_state, p = Optimisers.update(opt_state, p, grad)

    # Ensure p is a ComponentArray
    if !(p isa ComponentArray)
        p = ComponentArray(p, pM_axis)
    end

    #loss metrics
    loss_curr=deepcopy(loss_train(p))
    loss_curr_test=deepcopy(loss_test(p))
    append!(l, [loss_curr])
    append!(l_test, [loss_curr_test])
    append!(p_list, [deepcopy(p)])

    set_description(iters, string("Loss:", loss_curr))
    i_current = i_current + 1

    if i%n_plot_save==0
        plot_save(l, l_test, p_list, i)
    end
    # # Early stopping check
    # if loss_curr_test < best_loss - 1e-6
    # best_loss = loss_curr_test
    # epochs_since_improve = 0
    # else
    #     epochs_since_improve += 1
    # end

    # if epochs_since_improve >= patience
    #     println("⏹️  Early stopping at epoch $i — validation loss plateaued.")
    #     plot_save(l, l_test, p_list, i)
    #     break
    # end
end









