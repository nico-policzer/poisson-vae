python ./scripts/hparam_search.py --base-config ./configs/allen_vc/pVAE.yaml --output-dir ./configs/allen_vc/beta_search --sweep beta=1:5:2 --run-train
./plot_four_latent_dims_sweep.sh ./configs/allen_vc/beta_search
python ./scripts/plot_poisson_likelihood_sweep.py --sweep-dir configs/allen_vc/beta_search --x-param beta



