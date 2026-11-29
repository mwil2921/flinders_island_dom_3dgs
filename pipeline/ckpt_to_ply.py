"""Convert a gsplat checkpoint to a 3D Gaussian Splatting PLY file.

Reads the splats dictionary of a gsplat checkpoint (.pt) and writes a
binary little-endian PLY with the fields of the original 3DGS format: x, y,
z; f_dc_0 to f_dc_2; f_rest_0 to f_rest_44 (higher-order SH, channel-major);
opacity (logit); scale_0 to scale_2 (log); and rot_0 to rot_3. Values are
written raw, as the trainer keeps them. Takes the checkpoint and output
paths as arguments, for example
$FLINDERS_ROOT/results/castle_mcmc_s1/ckpts/ckpt_29999_rank0.pt. Run in
WSL with the gsplat venv's Python. Prints the splat count and file size.

Run from the project root:

    python3 pipeline/ckpt_to_ply.py <ckpt.pt> <out.ply>

Author: Mark Williams
Project: Digital Outcrop Modelling Methods for Geoheritage:
         Current Practice and Emerging Approaches
"""

__author__ = "Mark Williams"

import sys

import numpy as np
import torch

src, dst = sys.argv[1], sys.argv[2]
ck = torch.load(src, map_location="cpu")["splats"]

# N x 3
means = ck["means"].numpy().astype(np.float32)
# N x 3 (1 x 3 per splat)
sh0 = ck["sh0"].numpy().astype(np.float32).reshape(len(means), 3)
# N x 15 x 3
shN = ck["shN"].numpy().astype(np.float32)
# N x 1 (logit)
opac = ck["opacities"].numpy().astype(np.float32).reshape(-1, 1)
# N x 3 (log)
scales = ck["scales"].numpy().astype(np.float32)
# N x 4
quats = ck["quats"].numpy().astype(np.float32)

N = len(means)
# 3DGS stores higher-order SH channel-major: all R coefficients, then G, then B
# N x 45
f_rest = shN.transpose(0, 2, 1).reshape(N, -1)

names = ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2"]
names += ["f_rest_%d" % i for i in range(f_rest.shape[1])]
names += ["opacity", "scale_0", "scale_1", "scale_2",
          "rot_0", "rot_1", "rot_2", "rot_3"]
data = np.concatenate(
    [means, sh0, f_rest, opac, scales, quats], axis=1).astype("<f4")

header = "ply\nformat binary_little_endian 1.0\nelement vertex %d\n" % N
header += "".join("property float %s\n" % n for n in names)
header += "end_header\n"
with open(dst, "wb") as fh:
    fh.write(header.encode("ascii"))
    fh.write(data.tobytes())
print("wrote %d splats to %s (%.1f MB)"
      % (N, dst, (len(header) + data.nbytes) / 1e6))
