# SurfaceGuard AI

This Streamlit app runs the two-member Model 3 blend from
`final_notebook_simple/final_notebook_ensemble.ipynb` on CPU. It uses
ResNet-34 (`model3-unet-resnet34:v2`), EfficientNet-B3
(`model3-unet-effb3:v0`), and the saved settings from `model3-ensemble:v0`.

Open an 800 × 128 or proportionally sized strip, then select **Predict** to
see a 4-class mask overlay. The app uses RGB inputs, ImageNet normalization,
original/horizontal/vertical flip predictions, and the calibrated blend and
connected-component filtering.

## Run locally

Use Python 3.12. In this folder, install dependencies and start the app.

```sh
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

`weights.pt` must contain both trained state dictionaries under the keys
`resnet34` and `efficientnet-b3`. The source checkpoint SHA-256 values are
recorded in the main project under
`experiments/dice_audit_20261129/audit_v1/results/audit_v1/provenance.json`.

## Streamlit Community Cloud

Push this folder's deployment files to the root of a dedicated GitHub
repository. Install Git LFS before staging `weights.pt` so the checked-in
`.gitattributes` applies. In Streamlit Community Cloud, deploy `app.py` from
the repository's main branch with Python 3.12.
