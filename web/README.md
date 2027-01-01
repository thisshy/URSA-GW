# Waveform Lab

The [live generator](https://thisshy.github.io/URSA-GW/generate/) submits one binary at a time to a shared GPU. The [explorer](https://thisshy.github.io/URSA-GW/) uses previously computed signals.

## Interpret the plots

- Both masses are in the detector frame. The BBH reference frequency is 300 Hz divided by the numerical total mass in solar masses. Redshift converts the detector mass to a source mass for the scaling routine. Distance is independent of redshift.
- The two panels are separate time windows. Their positions follow the chirp timescale and the merger scale. Each panel uses a common strain scale for both polarizations and the pinned signal. The dashed reference is shown where the two time or frequency ranges overlap.
- The model predicts complex frequency-domain strain. For visualization, we divide out the analytic carrier, interpolate the residual, restore the carrier and take an inverse Fourier transform. Zero time is the peak of the combined analytic polarization envelope. These short windows are for visualization. Use the full spectra for analysis.
- For a calibrated nonspinning BNS with the NRPM option enabled, the second panel shows the first 18 ms after the peak. The download retains the merger window as well.
- Inference time includes angular projection and distance scaling. A new parameter region may require a CUDA graph capture. The end-to-end time includes the separate time transform, serialization and network round trip.

## Download

**Download NPZ** recomputes the displayed parameters. The native positive frequencies in Hz and the full complex spectra in seconds are stored in `frequency_hz`, `h_plus` and `h_cross`. Read the sampled time windows from `inspiral_seconds`, `inspiral_plus`, `inspiral_cross` and the corresponding `merger_` or `postmerger_` keys. The file also contains `inputs`, `input_labels`, `source`, `mass_frame`, `angle_unit`, `model` and `postmerger`. Use `numpy.load(path, allow_pickle=False)`.

## Running the service

The optional demo uses Python 3.12 on Linux with a CUDA GPU. From the project root, install the CUDA build of PyTorch and the [model files](../README.md#model-files), then run `python -m pip install ".[cuda,web]"`. The client is in `docs/generate/`.

Run the worker and HTTP service as separate processes with a dedicated runtime directory. The example uses the same account for a local test.

```sh
mkdir -p -m 700 socket
URSA_PREWARM=1 python web/worker.py
```

In a second terminal, start the API.

```sh
URSA_ORIGIN=http://127.0.0.1:8080 python web/api.py
```

Serve `docs/` at `http://127.0.0.1:8080` and reverse proxy only `/v1/health`, `/v1/generate` and `/v1/download` to `127.0.0.1:18741`. The browser uses the same origin on localhost. Other deployments must configure their own HTTPS endpoint in `lab.js`.

The worker takes a fixed-length binary request over a Unix socket. The API validates the allowed fields before passing them on. Both layers enforce the physical domain. The service has one inference slot and permits 12 requests per client and 48 total per rolling minute. The GPU cache is cleared after 1,800 seconds of inactivity by default. Configure paths with `URSA_MODELS` and `URSA_SOCKET`.

For an Internet-facing deployment, restrict filesystem access separately for the gateway and worker, use a dedicated HTTPS proxy and set `URSA_ORIGIN` and `URSA_HOST`. In this mode the proxy must supply a trusted, overwritten `CF-Connecting-IP` header. Keep the API on loopback and keep the model directory outside the static site. The application does not write input parameters or generated waveforms to disk.
