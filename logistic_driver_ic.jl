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
using Printf

include("src/KolmogorovArnold.jl")
using .KolmogorovArnold
include("Activation_getter.jl")

println("Threads available: ", Threads.nthreads())

combos = [(5, 8)]

# ============================================================
# GLOBAL FLAGS
# ============================================================
is_restart  = false
is_prune    = false
sparse_on   = 1
do_kfold    = true
n_folds     = 5

# ============================================================
# TRAINING SETTINGS
# ============================================================
N_iter      = 100000
patience    = 20000
n_plot_save = 3000

# ============================================================
# INITIAL CONDITIONS
# 4 ICs covering diverse regions of state space.
# IC1 is the representative IC used for plotting and k-fold.
# IC5 [0.6,0.3] and IC6 [0.5,0.5] dropped — near-plateau by t=350.
# ============================================================
u0s    = [[0.1, 0.1], [0.1, 0.5], [0.5, 0.1], [0.3, 0.6]]
u0_rep = u0s[1]
n_ics  = length(u0s)

# ============================================================
# DATA GENERATION — old params
# ============================================================
timestep    = 0.1
rng         = Random.default_rng()
Random.seed!(rng, 0)

tspan       = (0.0, 500.0)
tspan_train = (0.0, 350.0)

#          rS,     rR,    K,   aSS, aSR, aRR, aRS, treatment_sens
p_true = [0.020, 0.015, 1.0, 1.0, 0.2, 1.0, 0.4, 0.1]

function logistic!(du, u, p, t)
    rS, rR, K, aSS, aSR, aRR, aRS, treatment_sens = p
    du[1] = rS * u[1] * (1 - (aSS * u[1] + aSR * u[2]))
    du[2] = rR * u[2] * (1 - (aRS * u[1] + aRR * u[2]))
end

t_train_coarse = collect(0.0:1.0:tspan_train[2])
t_test_coarse  = collect(0.0:1.0:tspan[2])

# Generate data for all ICs
solutions = [
    solve(ODEProblem(logistic!, u0, tspan, p_true),
          Tsit5(), abstol=1e-12, reltol=1e-12, saveat=timestep)
    for u0 in u0s
]

t         = solutions[1].t
end_index = Int64(floor(length(t) * tspan_train[2] / tspan[2]))

Xn_train_coarses = [Array(sol)[:, 1:10:end_index+1] for sol in solutions]
Xn_test_coarses  = [Array(sol)[:, 1:10:end]         for sol in solutions]

println("ICs loaded: $n_ics")
for (i, u0) in enumerate(u0s)
    println("  IC$i $u0 — train size: $(size(Xn_train_coarses[i]))")
end

basis_func = rbf
normalizer = tanh_fast

# ============================================================
# METRICS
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
# K-FOLD — runs on representative IC1 only
# ============================================================
function run_kfold_eval(p_best, kan1, stM, pM_axis, combo_tag, n_folds)
    println("\n--- K-Fold Evaluation ($n_folds folds) [$combo_tag] — IC1 only ---")
    total_points = size(Xn_test_coarses[1], 2)
    fold_size    = div(total_points, n_folds)
    fold_r2_xS   = Float64[]
    fold_r2_xR   = Float64[]
    fold_rmse_xS = Float64[]
    fold_rmse_xR = Float64[]

    full_node = NeuralODE(kan1, tspan, Tsit5(),
                          saveat=t_test_coarse, abstol=1e-6, reltol=1e-6)
    pred_full = Array(full_node(u0_rep, ComponentArray(p_best, pM_axis), stM)[1])

    for k in 1:n_folds
        fold_start = (k - 1) * fold_size + 1
        fold_end   = min(k * fold_size, total_points)
        true_fold  = Xn_test_coarses[1][:, fold_start:fold_end]
        pred_fold  = pred_full[:, fold_start:fold_end]
        println("\n  Fold $k — t = $(t_test_coarse[fold_start]) to $(t_test_coarse[fold_end]):")
        m = compute_metrics(true_fold, pred_fold, "FOLD $k", combo_tag)
        push!(fold_r2_xS,   m["xS_R2"])
        push!(fold_r2_xR,   m["xR_R2"])
        push!(fold_rmse_xS, m["xS_RMSE"])
        push!(fold_rmse_xR, m["xR_RMSE"])
    end

    println("\n  K-Fold Summary [$combo_tag]:")
    println("    xS — mean R²: $(round(mean(fold_r2_xS),digits=4))  std: $(round(std(fold_r2_xS),digits=4))  mean RMSE: $(round(mean(fold_rmse_xS),digits=6))")
    println("    xR — mean R²: $(round(mean(fold_r2_xR),digits=4))  std: $(round(std(fold_r2_xR),digits=4))  mean RMSE: $(round(mean(fold_rmse_xR),digits=6))")
end

# ============================================================
# PRUNING — unchanged from original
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
        println("Warning: All nodes pruned, keeping node $best_node.")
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
    fname     = "Logistic_kanode_$(combo_tag)_multi_ic"
    add_path  = "results_logistic/$(combo_tag)_multi_ic/"
    figpath   = dir * add_path * "figs"
    ckptpath  = dir * add_path * "checkpoints"
    mkpath(figpath)
    mkpath(ckptpath)
    mkpath(figpath * "/training")

    println("\n" * "="^60)
    println("Starting combo: layer_width=$layer_width, grid_size=$grid_size  [multi-IC]")
    println("="^60)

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
    l_ics      = [Float64[] for _ in 1:n_ics]
    l_test_ics = [Float64[] for _ in 1:n_ics]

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
            l      = collect(Float64, filter(x -> x != 0.0, matread(load_file)["loss"]))
            l_test = collect(Float64, filter(x -> x != 0.0, matread(load_file)["loss_test"]))
            # Load per-IC losses if available
            mat_data = matread(load_file)
            for i in 1:n_ics
                key_train = "loss_ic$(i)"
                key_test  = "loss_test_ic$(i)"
                if haskey(mat_data, key_train)
                    l_ics[i]      = collect(Float64, filter(x -> x != 0.0, mat_data[key_train]))
                    l_test_ics[i] = collect(Float64, filter(x -> x != 0.0, mat_data[key_test]))
                end
            end
        else
            println("No checkpoint found for $combo_tag, starting from scratch.")
            l      = Float64[]
            l_test = Float64[]
            p_list = []
            p = ComponentArray(deepcopy(getdata(ComponentArray(pM))) ./ 1e5, pM_axis)
        end
    else
        l      = Float64[]
        l_test = Float64[]
        p_list = []
        p = ComponentArray(deepcopy(getdata(ComponentArray(pM))) ./ 1e5, pM_axis)
    end

    # ----------------------------------------------------------
    # NeuralODE wrappers
    # ----------------------------------------------------------
    train_node      = NeuralODE(kan1, tspan_train, Tsit5(),
                                saveat=t_train_coarse, abstol=1e-6, reltol=1e-6)
    train_node_test = NeuralODE(kan1, tspan, Tsit5(),
                                saveat=t_test_coarse, abstol=1e-6, reltol=1e-6)

    function predict_ic(p, u0)
        Array(train_node(u0, p, stM)[1])
    end

    function predict_test_ic(p, u0)
        Array(train_node_test(u0, p, stM)[1])
    end

    function reg_loss(p, act_reg=1.0, entropy_reg=1.0)
        l1_temp         = abs.(p)
        activation_loss = sum(l1_temp)
        entropy_temp    = l1_temp / activation_loss
        entropy_loss    = -sum(entropy_temp .* log.(entropy_temp))
        return activation_loss * act_reg + entropy_loss * entropy_reg
    end

    # Mean MSE across all ICs
    function loss(p)
        ic_losses = [mean(abs2, Xn_train_coarses[i] .- predict_ic(p, u0s[i])) for i in 1:n_ics]
        loss_temp = mean(ic_losses)
        if sparse_on == 1
            loss_temp += reg_loss(p, learn_rate, 0)
        end
        return loss_temp
    end

    function loss_train(p)
        p_ca = ComponentArray(p, pM_axis)
        mean([mean(abs2, Xn_train_coarses[i] .- predict_ic(p_ca, u0s[i])) for i in 1:n_ics])
    end

    function loss_test(p)
        p_ca = ComponentArray(p, pM_axis)
        mean([mean(abs2, Xn_test_coarses[i] .- predict_test_ic(p_ca, u0s[i])) for i in 1:n_ics])
    end

    function loss_per_ic_train(p)
        p_ca = ComponentArray(p, pM_axis)
        [mean(abs2, Xn_train_coarses[i] .- predict_ic(p_ca, u0s[i])) for i in 1:n_ics]
    end

    function loss_per_ic_test(p)
        p_ca = ComponentArray(p, pM_axis)
        [mean(abs2, Xn_test_coarses[i] .- predict_test_ic(p_ca, u0s[i])) for i in 1:n_ics]
    end

    # ----------------------------------------------------------
    # Plot/save — 4 separate PNGs, one per IC
    # ----------------------------------------------------------
    function plot_save(l, l_test, l_ics, l_test_ics, p_list, epoch)
        # Loss curve — mean across ICs
        plt = Plots.plot(l, yaxis=:log, label="train (mean)", dpi=600)
        plot!(l_test, yaxis=:log, label="test (mean)")
        xlabel!("Epoch")
        ylabel!("Loss")
        title!("$combo_tag | Mean Loss across ICs")
        png(plt, figpath * "/loss.png")

        # Per-IC loss curves
        plt_ic = Plots.plot(title="$combo_tag | Per-IC Train Loss", yaxis=:log, dpi=600)
        for i in 1:n_ics
            if length(l_ics[i]) > 0
                plot!(plt_ic, l_ics[i], label="IC$i $(u0s[i])")
            end
        end
        xlabel!("Epoch")
        ylabel!("Loss")
        png(plt_ic, figpath * "/loss_per_ic.png")

        p_curr       = p_list[end]
        node_plot    = NeuralODE(kan1, tspan, Tsit5(),
                                 saveat=timestep, abstol=1e-9, reltol=1e-9)

        # One PNG per IC
        for (ic_idx, u0_ic) in enumerate(u0s)
            pred_ic  = node_plot(u0_ic, ComponentArray(p_curr, pM_axis), stM)[1]
            true_ic  = solve(ODEProblem(logistic!, u0_ic, tspan, p_true),
                             Tsit5(), abstol=1e-12, reltol=1e-12, saveat=timestep)

            plt_traj = scatter(true_ic, alpha=0.75, label=["True xS" "True xR"])
            plot!(pred_ic, label=["KAN xS" "KAN xR"])
            vline!([tspan_train[2]], color=:black, label="train/test split")
            xlabel!("Time")
            ylabel!("Population")
            title!("$combo_tag | IC$ic_idx $(u0_ic) | Epoch $epoch")
            png(plt_traj, figpath * "/training/results_ic$(ic_idx).png")
        end

        # Metrics on representative IC1
        pred_train_rep = predict_ic(ComponentArray(p_curr, pM_axis), u0_rep)
        pred_test_rep  = predict_test_ic(ComponentArray(p_curr, pM_axis), u0_rep)

        println("\n--- Metrics at Epoch $epoch [$combo_tag] — IC1 (representative) ---")
        m_train = compute_metrics(Xn_train_coarses[1], pred_train_rep, "TRAIN IC1", combo_tag)
        m_test  = compute_metrics(Xn_test_coarses[1],  pred_test_rep,  "TEST IC1",  combo_tag)

        println("\n  Per-IC train loss at epoch $epoch:")
        ic_train_losses = loss_per_ic_train(ComponentArray(p_curr, pM_axis))
        ic_test_losses  = loss_per_ic_test(ComponentArray(p_curr, pM_axis))
        for i in 1:n_ics
            @printf("    IC%d %s — train: %.8f  test: %.8f\n",
                    i, u0s[i], ic_train_losses[i], ic_test_losses[i])
        end

        # Save checkpoint
        n_saved = length(p_list)
        p_len   = length(p_list[1])
        p_list_ = zeros(n_saved, p_len, 1)
        for j = 1:n_saved
            p_list_[j, 1:length(p_list[j]), 1] = p_list[j]
        end
        l_arr      = zeros(n_saved)
        l_test_arr = zeros(n_saved)
        for j = 1:n_saved
            l_arr[j]      = l[j]
            l_test_arr[j] = l_test[j]
        end

        file = matopen(ckptpath * "/" * fname * "_results.mat", "w")
        write(file, "p_list",    p_list_)
        write(file, "loss",      l_arr)
        write(file, "loss_test", l_test_arr)
        write(file, "size_KAN",  [num_layers, layer_width, grid_size])
        write(file, "n_ics",     Float64(n_ics))
        # Per-IC losses
        for i in 1:n_ics
            ic_arr      = zeros(n_saved)
            ic_test_arr = zeros(n_saved)
            for j in 1:min(n_saved, length(l_ics[i]))
                ic_arr[j]      = l_ics[i][j]
                ic_test_arr[j] = l_test_ics[i][j]
            end
            write(file, "loss_ic$(i)",      ic_arr)
            write(file, "loss_test_ic$(i)", ic_test_arr)
        end
        # Metrics IC1
        write(file, "train_xS_MSE",  m_train["xS_MSE"])
        write(file, "train_xS_RMSE", m_train["xS_RMSE"])
        write(file, "train_xS_MAE",  m_train["xS_MAE"])
        write(file, "train_xS_R2",   m_train["xS_R2"])
        write(file, "train_xR_MSE",  m_train["xR_MSE"])
        write(file, "train_xR_RMSE", m_train["xR_RMSE"])
        write(file, "train_xR_MAE",  m_train["xR_MAE"])
        write(file, "train_xR_R2",   m_train["xR_R2"])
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
    # Training loop
    # ----------------------------------------------------------
    opt       = Flux.AdamW(learn_rate)
    opt_state = Optimisers.setup(opt, p)

    best_train_loss  = Inf
    best_test_loss   = Inf
    no_improve_train = 0
    no_improve_test  = 0
    stopped_early    = false
    i_current        = length(l) + 1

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

        # Per-IC losses
        ic_train = loss_per_ic_train(p)
        ic_test  = loss_per_ic_test(p)
        for i in 1:n_ics
            append!(l_ics[i],      [ic_train[i]])
            append!(l_test_ics[i], [ic_test[i]])
        end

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
            plot_save(l, l_test, l_ics, l_test_ics, p_list, i_current)
            stopped_early = true
            break
        end

        if i % n_plot_save == 0
            plot_save(l, l_test, l_ics, l_test_ics, p_list, i_current)
        end
    end

    if !stopped_early
        plot_save(l, l_test, l_ics, l_test_ics, p_list, i_current)
    end

    if do_kfold
        run_kfold_eval(p_list[end], kan1, stM, pM_axis, combo_tag, n_folds)
    end

    println("\nFinished combo: $combo_tag")
    println("  Final train loss: $(l[end])")
    println("  Final test loss:  $(l_test[end])")
end

println("\nAll combos completed.")