# Waveform Lab

The [live generator](https://thisshy.github.io/URSA-GW/generate/) submits one binary at a time to a shared GPU. The [explorer](https://thisshy.github.io/URSA-GW/) uses previously computed signals.

## Interpret the plots

- Both masses are in the detector frame. The BBH reference frequency is 300 Hz divided by the numerical total mass in solar masses. Redshift converts the detector mass to a source mass for the scaling routine. Distance is independent of redshift.
- **Time domain** opens on the full reconstructed signal. Drag across the main plot to select a time interval. Zoom with the wheel or pinch, pan by dragging the highlighted interval below, or resize it at either end. Double-click or select **Full** to reset. The arrow keys pan, + and − zoom, and Home resets the view. **Split view** retains the two detailed windows.
- The model predicts complex frequency-domain strain. We divide out the analytic carrier, interpolate the residual, restore the carrier and take an inverse Fourier transform. Zero time is the peak of the joint analytic envelope. The start of the effective in-band signal is estimated from sustained power above the early spectral leakage floor. The periodic FFT buffer extends beyond this interval.
- Standard BNS ends at the peak. With NRPM, the full trace includes the 0.5 s extension, and **Postmerger** zooms into the first 18 ms. The BBH and NSBH views retain the ringdown with 120 ms at the reference BBH mass and 18 ms for NSBH. BBH times scale with detector-frame total mass.
- The interactive plot uses 16-bit amplitudes at every reconstructed sample time. Zooming happens locally. Dense views retain each column's extrema in time order. Both polarizations and the dashed comparison share a scale within the displayed interval.
- Inference time includes angular projection and distance scaling. A new parameter region may require a CUDA graph capture. The separate time transform uses double precision. SciPy fits the sparse residual spline, then the GPU evaluates it on the dense grid, reconstructs the spectrum, runs the inverse FFT and selects the visible signal around the joint peak. The end-to-end time also includes serialization and the network round trip.
- Switching back to a binary class with unchanged inputs restores its most recent successful plot in the current tab. Generating or downloading always makes a new request. The browser retries transient connection failures automatically.

## Download

**Download NPZ** recomputes the displayed parameters. Use `full_seconds`, `full_plus` and `full_cross` for the full unquantized time series at any zoom level. The native positive frequencies in Hz and complex spectra in seconds are stored in `frequency_hz`, `h_plus` and `h_cross`. The `inspiral_`, `merger_` and optional `postmerger_` arrays contain the detailed windows. The file also contains `inputs`, `input_labels`, `source`, `mass_frame`, `angle_unit`, `model` and `postmerger`. Use `numpy.load(path, allow_pickle=False)`.

## Running the service

The optional demo uses Python 3.12 on Linux with a CUDA GPU. From the project root, install the CUDA build of PyTorch and the [model files](../README.md#model-files), then run `python -m pip install ".[cuda,web]"`. The client is in `docs/generate/`.

Run the worker and HTTP service as separate processes with a dedicated runtime directory. The example uses the same account for a local test.

```sh
mkdir -p -m 700 socket
URSA_PREWARM=1 URSA_IDLE_SECONDS=0 python web/worker.py
```

In a second terminal, start the API.

```sh
URSA_ORIGIN=http://127.0.0.1:8080 python web/api.py
```

Serve `docs/` at `http://127.0.0.1:8080` and reverse proxy only `/v1/health`, `/v1/generate` and `/v1/download` to `127.0.0.1:18741`. The browser uses the same origin on localhost. Other deployments must configure their own HTTPS endpoint in `lab.js`.

The worker takes a fixed-length binary request over a Unix socket. The API validates the allowed fields before passing them on. Both layers enforce the physical domain. The service has one inference slot and permits 12 requests per client and 48 total per rolling minute. Configure paths with `URSA_MODELS` and `URSA_SOCKET`.

`URSA_PREWARM=1` loads BBH, BNS, NSBH and the optional BNS postmerger model at startup. Each model runs a sample through the time transform before reporting ready, so the first request can reuse the CUDA FFT plan. Set `URSA_IDLE_SECONDS=0` to keep the models in GPU memory while the worker is running. Omit this setting to release them after 1,800 seconds of inactivity.

For an Internet-facing deployment, restrict filesystem access separately for the gateway and worker, use a dedicated HTTPS proxy and set `URSA_ORIGIN` and `URSA_HOST`. In this mode the proxy must supply a trusted, overwritten `CF-Connecting-IP` header. Keep the API on loopback and keep the model directory outside the static site. The application does not write input parameters or generated waveforms to disk.
