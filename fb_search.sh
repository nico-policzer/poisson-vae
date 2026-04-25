python ./scripts/hparam_search.py --base-config ./configs/allen_vc/pVAE_fb=0.5.yaml --output-dir ./configs/allen_vc/search_fb --sweep free_bits=0:1:0.5 --run-train
./plot_four_latent_dims_sweep.sh ./configs/allen_vc/search_fb
python ./scripts/plot_poisson_likelihood_sweep.py --sweep-dir configs/allen_vc/search_fb --x-param free_bits