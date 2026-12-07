"""Import this FIRST in every fastvit_* script: caps library thread pools before numpy / torch / cv2 are imported.
Cloud GPU boxes report 255 vCPUs; unbounded OpenMP / BLAS / OpenCV pools fork-bomb them."""
import os

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = str(min(int(os.environ.get(_k, 8)), 8))
os.environ["OPENCV_FOR_THREADS_NUM"] = "1"
