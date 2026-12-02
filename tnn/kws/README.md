# Stage 1: keyword spotting on the Zybo mic (spec, not built yet)

Goal: say a word into the Zybo Z7's on-board audio codec (SSM2603) and see an LED light up.
The whole path runs in fabric. Compare against MLPerf Tiny KWS entries.

## Task
- Google Speech Commands v2, 12 classes (10 words + silence + unknown), the MLPerf Tiny setup.
- 1 s windows at 16 kHz, with an inference every 20–40 ms when always-on.

## Front end (must be cheap too, and must have an integer golden model)
1. 16 kHz PCM → frames of 512 samples with hop 320. Use a fixed-point window (Hann table in ROM).
2. Fixed-point real FFT (512) → power spectrum. Or avoid the FFT entirely: a **ternary
   learned filterbank** (1-D conv over raw audio) goes through the same compiler as the network.
   That is the stronger demo, and worth trying first.
3. Mel filterbank (40 bands) is a fixed sparse non-negative matrix. Quantize it and send it
   through `compiler.py` like any other layer.
4. log ≈ leading-one position + mantissa bits (priority encoder), 8-bit output.

## Model
- Small ternary DS-CNN or 1-D temporal CNN, about 20–80k weights, 8-bit activations.
- Convolutions reuse weights over time: hardwire **one** kernel bank and time-multiplex it.
  Each kernel is a compiled adder graph, as in stage 0.
- Reuse `train.py`'s `Ternary` / `FloorSTE` and the golden-model discipline: the training
  forward pass must equal the integer model.

## Gates
1. Integer golden accuracy within about 2 points of float (target ≥ 90% on 12-class v2).
2. Bit-exact Icarus sim on the full test split.
3. LUTs fit the Zybo alongside the I²S/codec interface.
4. Live demo, plus energy per inference from Vivado power and a USB meter.

## Needed
- `pip install torchaudio` (dataset download is about 2.3 GB)
- Digilent's Zybo Z7 audio reference design for the codec's I²C config and I²S.
