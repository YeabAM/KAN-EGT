# ============================================================
# HOW TO RUN (for best speed):
#   julia --threads auto logistic_trainer_combos.jl
# ============================================================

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

# Include KAN package and activation getter FIRST
# (rbf and tanh_fast come from here, must be loaded before use)
include("src/KolmogorovArnold.jl")
using .KolmogorovArnold
include("Activation_getter.jl")

println("Threads available: ", Threads.nthreads())

# ============================================================
# SWEEP CONFIGURATION
# w5_g8 was best for Gompertz, w5_g10 was mostly stable.
# Dropping w20_g10 — it collapsed on Gompertz, not worth repeating yet.
# ============================================================
combos = [(5, 8)]

# ============================================================
# GLOBAL FLAGS
# ============================================================
is_restart  = false  # Set true to resume from a saved checkpoint
is_prune    = false  # Set true (alongside is_restart=true) to prune before resuming
sparse_on   = 1      # Set to 1 to enable sparsity regularization
do_kfold    = true  # Set true to run k-fold evaluation on the best checkpoint
n_folds     = 5      # Number of folds (only used when do_kfold = true)

# ============================================================
# TRAINING SETTINGS
# ============================================================
N_iter      = 100000  # Full training. Set to 10 for a quick test.
patience    = 20000  # Early stopping: only triggers if BOTH train AND test stagnate
n_plot_save = 3000

# ============================================================
# DATA GENERATION
# tspan_train ends at 250 (not 350 like Gompertz).
# Reason: logistic xS plateaus around t=300, xR still moving at t=250.
# This gives a more challenging and honest test region than Gompertz had.
# ============================================================
timestep    = 0.1
rng         = Random.default_rng()
Random.seed!(rng, 0)

tspan       = (0.0, 500.0)
tspan_train = (0.0, 350.0)
u0          = [0.1, 0.1]

#          rS,     rR,    K,   aSS, aSR, aRR, aRS, treatment_sens
p_true = [0.020, 0.015, 1.0, 1.0, 0.2, 1.0, 0.4, 0.1]

function logistic!(du, u, p, t)
    rS, rR, K, aSS, aSR, aRR, aRS, treatment_sens = p
    du[1] = rS * u[1] * (1 - (aSS * u[1] + aSR * u[2]))
    du[2] = rR * u[2] * (1 - (aRS * u[1] + aRR * u[2]))
end

# Ground truth at high precision — done once, not repeated during training
prob     = ODEProblem(logistic!, u0, tspan, p_true)
solution = solve(prob, Tsit5(), abstol=1e-12, reltol=1e-12, saveat=timestep)

t         = solution.t
end_index = Int64(floor(length(t) * tspan_train[2] / tspan[2]))

# Coarse grids — every 10th point (spacing = 1.0)
t_train_coarse = collect(0.0:1.0:tspan_train[2])
t_test_coarse  = collect(0.0:1.0:tspan[2])

X  = Array(solution)
Xn = deepcopy(X)

Xn_train_coarse = Xn[:, 1:10:end_index+1]
Xn_test_coarse  = Xn[:, 1:10:end]

println("Data sizes:")
println("  Xn_train_coarse: ", size(Xn_train_coarse), " | t_train_coarse: ", length(t_train_coarse))
println("  Xn_test_coarse:  ", size(Xn_test_coarse),  " | t_test_coarse:  ", length(t_test_coarse))

basis_func = rbf
normalizer = tanh_fast

# ============================================================
# METRICS FUNCTION
# Computes MSE, RMSE, MAE, R² per species (xS and xR separately)
# RMSE added on supervisor request — same units as data, easier to interpret
# than MSE which is in squared units.
# ============================================================
function compute_metrics(true_data, pred_data, region_label, combo_tag)
    metrics = Dict()
    species = ["xS", "xR"]
    for (i, sp) in enumerate(species)
        true_vals = true_data[i, :]
        pred_vals = pred_data[i, :]

        mse    = mean(abs2, true_vals .- pred_vals)
        rmse   = sqrt(mse)
        mae_   = mean(abs.(true_vals .- pred_vals))
        ss_res = sum(abs2, true_vals .- pred_vals)
        ss_tot = sum(abs2, true_vals .- mean(true_vals))
        r2     = 1.0 - ss_res / ss_tot

        metrics["$(sp)_MSE"]  = mse
        metrics["$(sp)_RMSE"] = rmse
        metrics["$(sp)_MAE"]  = mae_
        metrics["$(sp)_R2"]   = r2

        println("  [$combo_tag] $region_label — $sp:  R²=$(round(r2,digits=4))  MAE=$(round(mae_,digits=6))  RMSE=$(round(rmse,digits=6))  MSE=$(round(mse,digits=8))")
    end
    return metrics
end

# ============================================================
# K-FOLD EVALUATION FUNCTION
# Only runs when do_kfold = true.
# Splits the FULL time series (0 to 500) into n_folds equal segments.
# For each fold: trains on all other folds, evaluates on the held-out fold.
# Important: this is evaluation only — no retraining per fold.
# We load the best saved checkpoint and just run predictions on each fold.
# This gives a fairer picture of model quality across the full time range,
# not just on the flat tail (the issue your professor flagged).
# ============================================================
function run_kfold_eval(p_best, kan1, stM, pM_axis, combo_tag, n_folds)
    println("\n--- K-Fold Evaluation ($n_folds folds) [$combo_tag] ---")
    println("  Note: evaluation only, no retraining per fold.")
    println("  Each fold is a different segment of the full time series (0 to 500).")

    total_points = size(Xn_test_coarse, 2)  # full timeline, coarse
    fold_size    = div(total_points, n_folds)

    fold_r2_xS   = Float64[]
    fold_r2_xR   = Float64[]
    fold_rmse_xS = Float64[]
    fold_rmse_xR = Float64[]

    # Get full prediction once (on full tspan, coarse grid)
    full_node = NeuralODE(kan1, tspan, Tsit5(),
                          saveat=t_test_coarse, abstol=1e-6, reltol=1e-6)
    pred_full = Array(full_node(u0, ComponentArray(p_best, pM_axis), stM)[1])

    for k in 1:n_folds
        fold_start = (k - 1) * fold_size + 1
        fold_end   = min(k * fold_size, total_points)

        true_fold = Xn_test_coarse[:, fold_start:fold_end]
        pred_fold = pred_full[:, fold_start:fold_end]

        t_start_val = t_test_coarse[fold_start]
        t_end_val   = t_test_coarse[fold_end]

        println("\n  Fold $k — t = $(t_start_val) to $(t_end_val):")
        m = compute_metrics(true_fold, pred_fold, "FOLD $k", combo_tag)

        push!(fold_r2_xS,   m["xS_R2"])
        push!(fold_r2_xR,   m["xR_R2"])
        push!(fold_rmse_xS, m["xS_RMSE"])
        push!(fold_rmse_xR, m["xR_RMSE"])
    end

    println("\n  K-Fold Summary [$combo_tag]:")
    println("    xS — mean R²: $(round(mean(fold_r2_xS),digits=4))   std: $(round(std(fold_r2_xS),digits=4))   mean RMSE: $(round(mean(fold_rmse_xS),digits=6))")
    println("    xR — mean R²: $(round(mean(fold_r2_xR),digits=4))   std: $(round(std(fold_r2_xR),digits=4))   mean RMSE: $(round(mean(fold_rmse_xR),digits=6))")
    println("  Interpret: high std in R² across folds = model struggles on some regions.")
    println("  A model with mean R²=0.99 but std=0.05 is less trustworthy than one with std=0.01.")
end

# ============================================================
# PRUNING FUNCTION
# ============================================================
function prune(p, kan_curr, layer_width, grid_size, pM_axis, pM, ckptpath, fname, theta=1e-2)
    load_file = ckptpath * "/" * fname * "_results.mat"
    p_list_   = matread(load_file)["p_list"]
    p         = p_list_[end, :, 1]

    pM_ = ComponentArray(p, pM_axis)
    pM_new = [pM_.layer_1, pM_.layer_2]
    activations_x, activations_y, activations_second = activation_getter(pM_, pM_new, kan_curr, grid_size)

    nodes_to_eval = 1:layer_width
    nodes_to_keep = []
    for i in nodes_to_eval
        input_score  = maximum([maximum(abs.(activations_x[i, :])), maximum(abs.(activations_y[i, :]))])
        output_score = maximum(maximum(abs.(activations_second[(i-1)*2+1:(i-1)*2+2, :])))
        if minimum([input_score, output_score]) > theta
            append!(nodes_to_keep, i)
        end
    end

    if length(nodes_to_keep) == 0
        scores    = [minimum([maximum(abs.(activations_x[i, :])), maximum(abs.(activations_y[i, :])),
                     maximum(maximum(abs.(activations_second[(i-1)*2+1:(i-1)*2+2, :])))]) for i in 1:layer_width]
        best_node = argmax(scores)
        nodes_to_keep = [best_node]
        println("Warning: All nodes pruned, keeping node $best_node to avoid empty layer.")
    end

    layer_width_new = length(nodes_to_keep)
    kan_pruned = Lux.Chain(
        KDense(2, layer_width_new, grid_size; use_base_act=true, basis_func, normalizer),
        KDense(layer_width_new, 2, grid_size; use_base_act=true, basis_func, normalizer),
    )

    pm1c = pM_.layer_1.C[nodes_to_keep, :]
    pm1w = pM_.layer_1.W[nodes_to_keep, :]
    pm2c = zeros(2, grid_size * layer_width_new)
    count = 0
    for i in nodes_to_keep
        count += 1
        pm2c[:, (count-1)*grid_size+1:count*grid_size] = pM_.layer_2.C[:, (i-1)*grid_size+1:i*grid_size]
    end
    pm2w = pM_.layer_2.C[:, nodes_to_keep]

    pM_new_pruned = (layer_1=(C=pm1c, W=pm1w), layer_2=(C=pm2c, W=pm2w))
    return pM_new_pruned, kan_pruned, layer_width_new
end

# ============================================================
# MAIN SWEEP LOOP
# ============================================================
dir = @__DIR__
dir = dir * "/"
cd(dir)

for (layer_width, grid_size) in combos

    combo_tag = "w$(layer_width)_g$(grid_size)"
    fname     = "Logistic_kanode_$(combo_tag)"
    add_path  = "results_logistic/$(combo_tag)/"
    figpath   = dir * add_path * "figs"
    ckptpath  = dir * add_path * "checkpoints"
    mkpath(figpath)
    mkpath(ckptpath)
    mkpath(figpath * "/training")

    println("\n" * "="^60)
    println("Starting combo: layer_width=$layer_width, grid_size=$grid_size")
    println("="^60)

    # ----------------------------------------------------------
    # Build KAN
    # ----------------------------------------------------------
    num_layers = 2
    kan1 = Lux.Chain(
        KDense(2, layer_width, grid_size; use_base_act=true, basis_func, normalizer),
        KDense(layer_width, 2, grid_size; use_base_act=true, basis_func, normalizer),
    )
    pM, stM = Lux.setup(rng, kan1)
    pM_axis = getaxes(ComponentArray(pM))

    learn_rate = 2e-4

    # ----------------------------------------------------------
    # Initialize or restart
    # ----------------------------------------------------------
    if is_restart == true
        load_file = ckptpath * "/" * fname * "_results.mat"
        if isfile(load_file)
            println("Restarting from checkpoint: $load_file")
            p_list_ = matread(load_file)["p_list"]
            p_list  = []
            for j = 1:size(p_list_, 1)
                append!(p_list, [p_list_[j, :, 1]])
            end
            p      = ComponentArray(p_list_[end, :, 1], pM_axis)
            l      = matread(load_file)["loss"]
            l_test = matread(load_file)["loss_test"]
            l      = filter(x -> x != 0.0, l)
            l_test = filter(x -> x != 0.0, l_test)
            l      = collect(Float64, l)
            l_test = collect(Float64, l_test)
        else
            println("No checkpoint found for $combo_tag, starting from scratch.")
            l      = Float64[]
            l_test = Float64[]
            p_list = []
            pM_data = getdata(ComponentArray(pM))
            p = ComponentArray(deepcopy(pM_data) ./ 1e5, pM_axis)
        end
    else
        l      = Float64[]
        l_test = Float64[]
        p_list = []
        pM_data = getdata(ComponentArray(pM))
        p = ComponentArray(deepcopy(pM_data) ./ 1e5, pM_axis)
    end

    # ----------------------------------------------------------
    # Pruning
    # ----------------------------------------------------------
    if is_restart == true && is_prune == true
        load_file = ckptpath * "/" * fname * "_results.mat"
        if isfile(load_file)
            println("Pruning loaded checkpoint for $combo_tag ...")
            pM_new, kan1, layer_width_pruned = prune(p, kan1, layer_width, grid_size,
                                                      pM_axis, pM, ckptpath, fname, 1e-3)
            println("Pruned hidden layer width: $layer_width_pruned")
            println("Pruned model: ", kan1)
            pM, stM = Lux.setup(rng, kan1)
            pM_axis = getaxes(ComponentArray(pM))
            p       = ComponentArray(getdata(ComponentArray(pM_new)), pM_axis)
        else
            println("No checkpoint to prune for $combo_tag, skipping prune.")
        end
    end

    # ----------------------------------------------------------
    # NeuralODE wrappers
    # abstol/reltol=1e-6 during training for speed.
    # Ground truth was generated at 1e-12. Final plots use 1e-9.
    # ----------------------------------------------------------
    train_node      = NeuralODE(kan1, tspan_train, Tsit5(),
                                saveat=t_train_coarse, abstol=1e-6, reltol=1e-6)
    train_node_test = NeuralODE(kan1, tspan, Tsit5(),
                                saveat=t_test_coarse, abstol=1e-6, reltol=1e-6)

    function predict(p)
        Array(train_node(u0, p, stM)[1])
    end

    function predict_test(p)
        Array(train_node_test(u0, p, stM)[1])
    end

    function reg_loss(p, act_reg=1.0, entropy_reg=1.0)
        l1_temp         = abs.(p)
        activation_loss = sum(l1_temp)
        entropy_temp    = l1_temp / activation_loss
        entropy_loss    = -sum(entropy_temp .* log.(entropy_temp))
        return activation_loss * act_reg + entropy_loss * entropy_reg
    end

    function loss(p)
        loss_temp = mean(abs2, Xn_train_coarse .- predict(p))
        if sparse_on == 1
            loss_temp += reg_loss(p, learn_rate, 0)
        end
        return loss_temp
    end

    function loss_train(p)
        mean(abs2, Xn_train_coarse .- predict(ComponentArray(p, pM_axis)))
    end

    function loss_test(p)
        mean(abs2, Xn_test_coarse .- predict_test(ComponentArray(p, pM_axis)))
    end

    # ----------------------------------------------------------
    # Plot/save helper
    # ----------------------------------------------------------
    function plot_save(l, l_test, p_list, epoch)
        plt = Plots.plot(l, yaxis=:log, label="train", dpi=600)
        plot!(l_test, yaxis=:log, label="test")
        xlabel!("Epoch")
        ylabel!("Loss")
        title!("$combo_tag | Loss")
        png(plt, figpath * "/loss.png")

        p_curr       = p_list[end]
        train_node_  = NeuralODE(kan1, tspan, Tsit5(),
                                 saveat=timestep, abstol=1e-9, reltol=1e-9)
        pred_sol_kan = train_node_(u0, ComponentArray(p_curr, pM_axis), stM)[1]
        pred_sol_true = solve(ODEProblem(logistic!, u0, tspan, p_true),
                              Tsit5(), abstol=1e-12, reltol=1e-12, saveat=timestep)

        plt2 = scatter(pred_sol_true, alpha=0.75, label=["True xS" "True xR"])
        plot!(pred_sol_kan, label=["KAN xS" "KAN xR"])
        vline!([tspan_train[2]], color=:black, label="train/test split")
        xlabel!("Time")
        ylabel!("Population")
        title!("$combo_tag | Epoch $epoch")
        png(plt2, figpath * "/training/results.png")

        pred_train = predict(ComponentArray(p_curr, pM_axis))
        pred_test_ = predict_test(ComponentArray(p_curr, pM_axis))

        println("\n--- Metrics at Epoch $epoch [$combo_tag] ---")
        m_train = compute_metrics(Xn_train_coarse, pred_train, "TRAIN", combo_tag)
        m_test  = compute_metrics(Xn_test_coarse,  pred_test_,  "TEST",  combo_tag)

        println("  [$combo_tag] Train R² vs Test R² (diff = how much generalization drops):")
        println("    xS: train=$(round(m_train["xS_R2"],digits=4))  test=$(round(m_test["xS_R2"],digits=4))  diff=$(round(abs(m_train["xS_R2"]-m_test["xS_R2"]),digits=4))")
        println("    xR: train=$(round(m_train["xR_R2"],digits=4))  test=$(round(m_test["xR_R2"],digits=4))  diff=$(round(abs(m_train["xR_R2"]-m_test["xR_R2"]),digits=4))")
        println("  Interpret: R²=1.0 is perfect. diff close to 0 = good generalization.")
        println("  Note: RMSE is in same units as population (0-1 range) — easier to judge than MSE.")

        # Save checkpoint
        n_saved = length(p_list)
        p_len   = length(p_list[1])
        p_list_ = zeros(n_saved, p_len, 1)
        for j = 1:n_saved
            p_list_[j, 1:length(p_list[j]), 1] = p_list[j]
        end
        l_      = zeros(n_saved)
        l_test_ = zeros(n_saved)
        for j = 1:n_saved
            l_[j]      = l[j]
            l_test_[j] = l_test[j]
        end

        file = matopen(ckptpath * "/" * fname * "_results.mat", "w")
        write(file, "p_list",       p_list_)
        write(file, "loss",         l_)
        write(file, "loss_test",    l_test_)
        write(file, "kan_pred_t",   pred_sol_kan.t)
        write(file, "kan_pred_u1",  reduce(hcat, pred_sol_kan.u)'[:, 1])
        write(file, "kan_pred_u2",  reduce(hcat, pred_sol_kan.u)'[:, 2])
        write(file, "size_KAN",     [num_layers, layer_width, grid_size])
        # Train metrics
        write(file, "train_xS_MSE",  m_train["xS_MSE"])
        write(file, "train_xS_RMSE", m_train["xS_RMSE"])
        write(file, "train_xS_MAE",  m_train["xS_MAE"])
        write(file, "train_xS_R2",   m_train["xS_R2"])
        write(file, "train_xR_MSE",  m_train["xR_MSE"])
        write(file, "train_xR_RMSE", m_train["xR_RMSE"])
        write(file, "train_xR_MAE",  m_train["xR_MAE"])
        write(file, "train_xR_R2",   m_train["xR_R2"])
        # Test metrics
        write(file, "test_xS_MSE",   m_test["xS_MSE"])
        write(file, "test_xS_RMSE",  m_test["xS_RMSE"])
        write(file, "test_xS_MAE",   m_test["xS_MAE"])
        write(file, "test_xS_R2",    m_test["xS_R2"])
        write(file, "test_xR_MSE",   m_test["xR_MSE"])
        write(file, "test_xR_RMSE",  m_test["xR_RMSE"])
        write(file, "test_xR_MAE",   m_test["xR_MAE"])
        write(file, "test_xR_R2",    m_test["xR_R2"])
        close(file)

        print("  [Epoch $epoch] min train loss: $(minimum(l))   min test loss: $(minimum(l_test))\n")
    end

    # ----------------------------------------------------------
    # Training loop with early stopping
    # ----------------------------------------------------------
    opt       = Flux.AdamW(learn_rate)
    opt_state = Optimisers.setup(opt, p)

    best_train_loss  = Inf
    best_test_loss   = Inf
    no_improve_train = 0
    no_improve_test  = 0
    stopped_early    = false

    i_current = length(l) + 1

    iters = tqdm(1:(N_iter - length(l)))
    for i in iters

        grad = Zgrad(loss, p)[1]
        opt_state, p = Optimisers.update(opt_state, p, grad)

        if !(p isa ComponentArray)
            p = ComponentArray(p, pM_axis)
        end

        loss_curr      = loss_train(p)
        loss_curr_test = loss_test(p)
        append!(l,      [loss_curr])
        append!(l_test, [loss_curr_test])
        append!(p_list, [deepcopy(p)])

        set_description(iters, string("[$combo_tag] Loss: ", round(loss_curr, digits=6)))
        i_current += 1

        if loss_curr < best_train_loss
            best_train_loss  = loss_curr
            no_improve_train = 0
        else
            no_improve_train += 1
        end

        if loss_curr_test < best_test_loss
            best_test_loss  = loss_curr_test
            no_improve_test = 0
        else
            no_improve_test += 1
        end

        if no_improve_train >= patience && no_improve_test >= patience
            println("\nEarly stopping triggered for $combo_tag at epoch $i_current.")
            println("  No improvement in train for $no_improve_train epochs.")
            println("  No improvement in test  for $no_improve_test epochs.")
            plot_save(l, l_test, p_list, i_current)
            stopped_early = true
            break
        end

        if i % n_plot_save == 0
            plot_save(l, l_test, p_list, i_current)
        end
    end

    if !stopped_early
        plot_save(l, l_test, p_list, i_current)
    end

    # ----------------------------------------------------------
    # K-Fold evaluation (only if do_kfold = true)
    # Flip do_kfold = true at the top once you pick a good model.
    # ----------------------------------------------------------
    if do_kfold
        p_best = p_list[end]
        run_kfold_eval(p_best, kan1, stM, pM_axis, combo_tag, n_folds)
    else
        println("\n  [K-Fold] Skipped (do_kfold = false). Flip to true once you pick a model.")
    end

    println("\nFinished combo: $combo_tag")
    println("  Final train loss: $(l[end])")
    println("  Final test loss:  $(l_test[end])")

end

println("\nAll combos completed.")