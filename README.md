# SGD-Net

This repository contains the PyTorch implementation of the **ACM MM 2026** paper [SGD-Net: Bridging Semantics and Geometry in Teacher-Student Distillation for 3D Anomaly Detection](https://doi.org/10.1145/3767308.3836295).

**Linhao Han, Qinliang Su, Jianxing Yu, and Wenchao Xu**<br>
34th ACM International Conference on Multimedia (MM ’26)

SGD-Net combines semantic cues from a language-guided teacher with local geometry learned by a student to detect anomalous 3D objects and locate defects in point clouds.

## Quick start

With Python 3.11, run the following commands from the repository root. Replace `sample.pcd` with a point cloud from the `cap0` category.

```bash
python -m pip install -r requirements.txt
python -m sgdnet download
python -m sgdnet predict --checkpoint checkpoints/cap0_t100_s200 --category cap0 --cloud sample.pcd
```

The [cap0 checkpoint](checkpoints/cap0_t100_s200) uses 100 teacher epochs and 200 student epochs. The [40-class checkpoint](checkpoints/shapenet40_t1_s1) was trained for one epoch per stage to verify the pipeline.
