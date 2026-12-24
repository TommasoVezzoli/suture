# Allocated operating points at a smaller input

DERIVED by `scripts/pruned_smaller_inputs.py table`; regenerate, never edit. The solve's network of each allocated cell at each side, and the dense network; multiply-accumulates removed against the dense network at the native side. `*` marks a point another point of the same detector dominates.

## yolo_nas_pose_n

| kind | objective | cell | input | params removed | MACs removed | score |
|---|---|---|---|---|---|---|
| dense |  |  | 640 | 0.000 % | 0.000 % | 0.600780 * |
| dense |  |  | 576 | 0.000 % | 19.000 % | 0.592606 * |
| dense |  |  | 512 | 0.000 % | 36.000 % | 0.580257 * |
| pruned | macs | budget_1.0 | 640 | 11.859 % | 9.496 % | 0.600779 |
| pruned | macs | budget_1.0 | 576 | 11.859 % | 26.692 % | 0.593429 |
| pruned | macs | budget_1.0 | 512 | 11.859 % | 42.077 % | 0.578468 |
| pruned | macs | budget_1.5 | 640 | 13.755 % | 11.590 % | 0.592883 * |
| pruned | macs | budget_1.5 | 576 | 13.755 % | 28.388 % | 0.582571 |
| pruned | macs | budget_1.5 | 512 | 13.755 % | 43.418 % | 0.565423 |
| pruned | macs | budget_10.0 | 640 | 27.064 % | 31.219 % | 0.466041 * |
| pruned | macs | budget_10.0 | 576 | 27.064 % | 44.288 % | 0.450035 * |
| pruned | macs | budget_10.0 | 512 | 27.064 % | 55.980 % | 0.423447 |
| pruned | macs | budget_2.0 | 640 | 16.930 % | 13.429 % | 0.590845 * |
| pruned | macs | budget_2.0 | 576 | 16.930 % | 29.878 % | 0.580671 |
| pruned | macs | budget_2.0 | 512 | 16.930 % | 44.595 % | 0.564247 |
| pruned | macs | budget_3.0 | 640 | 18.358 % | 15.925 % | 0.583733 * |
| pruned | macs | budget_3.0 | 576 | 18.358 % | 31.899 % | 0.573446 * |
| pruned | macs | budget_3.0 | 512 | 18.358 % | 46.192 % | 0.555313 |
| pruned | macs | budget_5.0 | 640 | 20.384 % | 21.171 % | 0.559025 * |
| pruned | macs | budget_5.0 | 576 | 20.384 % | 36.148 % | 0.546350 * |
| pruned | macs | budget_5.0 | 512 | 20.384 % | 49.549 % | 0.527397 |
| pruned | macs | budget_7.5 | 640 | 24.843 % | 26.623 % | 0.513850 * |
| pruned | macs | budget_7.5 | 576 | 24.843 % | 40.564 % | 0.498863 * |
| pruned | macs | budget_7.5 | 512 | 24.843 % | 53.039 % | 0.475898 |
| pruned | params | budget_0.3 | 640 | 11.500 % | 6.221 % | 0.600897 |
| pruned | params | budget_0.3 | 576 | 11.500 % | 24.039 % | 0.594111 |
| pruned | params | budget_0.3 | 512 | 11.500 % | 39.982 % | 0.580501 * |
| pruned | params | budget_0.5 | 640 | 14.194 % | 6.818 % | 0.600403 * |
| pruned | params | budget_0.5 | 576 | 14.194 % | 24.523 % | 0.593603 |
| pruned | params | budget_0.5 | 512 | 14.194 % | 40.364 % | 0.580505 |
| pruned | params | budget_0.75 | 640 | 15.842 % | 7.776 % | 0.598376 * |
| pruned | params | budget_0.75 | 576 | 15.842 % | 25.298 % | 0.590886 * |
| pruned | params | budget_0.75 | 512 | 15.842 % | 40.976 % | 0.576426 * |
| pruned | params | budget_1.0 | 640 | 17.954 % | 8.213 % | 0.595739 * |
| pruned | params | budget_1.0 | 576 | 17.954 % | 25.653 % | 0.588715 * |
| pruned | params | budget_1.0 | 512 | 17.954 % | 41.257 % | 0.574009 * |
| pruned | params | budget_1.5 | 640 | 20.828 % | 9.054 % | 0.591501 * |
| pruned | params | budget_1.5 | 576 | 20.828 % | 26.334 % | 0.586490 * |
| pruned | params | budget_1.5 | 512 | 20.828 % | 41.795 % | 0.571703 * |
| pruned | params | budget_10.0 | 640 | 39.604 % | 21.079 % | 0.519841 * |
| pruned | params | budget_10.0 | 576 | 39.604 % | 36.074 % | 0.513040 * |
| pruned | params | budget_10.0 | 512 | 39.604 % | 49.490 % | 0.494856 * |
| pruned | params | budget_15.0 | 640 | 46.439 % | 26.523 % | 0.453107 * |
| pruned | params | budget_15.0 | 576 | 46.439 % | 40.484 % | 0.443115 * |
| pruned | params | budget_15.0 | 512 | 46.439 % | 52.975 % | 0.423577 * |
| pruned | params | budget_2.0 | 640 | 22.126 % | 9.718 % | 0.588493 * |
| pruned | params | budget_2.0 | 576 | 22.126 % | 26.872 % | 0.582915 |
| pruned | params | budget_2.0 | 512 | 22.126 % | 42.220 % | 0.568371 |
| pruned | params | budget_3.0 | 640 | 25.215 % | 11.229 % | 0.582501 * |
| pruned | params | budget_3.0 | 576 | 25.215 % | 28.096 % | 0.576959 * |
| pruned | params | budget_3.0 | 512 | 25.215 % | 43.187 % | 0.560576 * |
| pruned | params | budget_5.0 | 640 | 30.327 % | 13.338 % | 0.566413 * |
| pruned | params | budget_5.0 | 576 | 30.327 % | 29.804 % | 0.561177 * |
| pruned | params | budget_5.0 | 512 | 30.327 % | 44.536 % | 0.545148 * |
| pruned | params | budget_7.5 | 640 | 36.346 % | 19.109 % | 0.541886 * |
| pruned | params | budget_7.5 | 576 | 36.346 % | 34.479 % | 0.535321 * |
| pruned | params | budget_7.5 | 512 | 36.346 % | 48.230 % | 0.518220 * |

## rfdetr_large

| kind | objective | cell | input | params removed | MACs removed | score |
|---|---|---|---|---|---|---|
| dense |  |  | 704 | 0.000 % | 0.000 % | 0.565170 |
| dense |  |  | 576 | 0.000 % | 37.225 % | 0.547036 |
| dense |  |  | 512 | 0.000 % | 51.452 % | 0.531355 |
| pruned | macs | budget_0.02 | 704 | 5.852 % | 6.791 % | 0.548807 |
| pruned | macs | budget_0.02 | 576 | 5.852 % | 41.578 % | 0.525277 * |
| pruned | macs | budget_0.02 | 512 | 5.852 % | 54.845 % | 0.506712 |
| pruned | macs | budget_0.3 | 704 | 6.964 % | 9.035 % | 0.545327 * |
| pruned | macs | budget_0.3 | 576 | 6.964 % | 42.843 % | 0.520754 * |
| pruned | macs | budget_0.3 | 512 | 6.964 % | 55.765 % | 0.498075 |
| pruned | macs | budget_0.5 | 704 | 7.291 % | 10.240 % | 0.541877 * |
| pruned | macs | budget_0.5 | 576 | 7.291 % | 43.460 % | 0.515558 * |
| pruned | macs | budget_0.5 | 512 | 7.291 % | 56.189 % | 0.489884 |
| pruned | macs | budget_1.0 | 704 | 10.276 % | 12.914 % | 0.532164 * |
| pruned | macs | budget_1.0 | 576 | 10.276 % | 45.186 % | 0.503800 * |
| pruned | macs | budget_1.0 | 512 | 10.276 % | 57.551 % | 0.476910 |
| pruned | macs | budget_2.0 | 704 | 12.645 % | 16.793 % | 0.512312 * |
| pruned | macs | budget_2.0 | 576 | 12.645 % | 47.612 % | 0.480310 * |
| pruned | macs | budget_2.0 | 512 | 12.645 % | 59.397 % | 0.449710 |
| pruned | macs | budget_3.0 | 704 | 17.203 % | 19.240 % | 0.491942 * |
| pruned | macs | budget_3.0 | 576 | 17.203 % | 49.381 % | 0.459048 * |
| pruned | macs | budget_3.0 | 512 | 17.203 % | 60.882 % | 0.425763 |
| pruned | macs | budget_5.0 | 704 | 21.313 % | 22.930 % | 0.453201 * |
| pruned | macs | budget_5.0 | 576 | 21.313 % | 51.875 % | 0.418226 * |
| pruned | macs | budget_5.0 | 512 | 21.313 % | 62.882 % | 0.386103 |
| pruned | params | budget_0.05 | 704 | 6.432 % | 7.270 % | 0.547924 |
| pruned | params | budget_0.05 | 576 | 6.432 % | 41.907 % | 0.525189 * |
| pruned | params | budget_0.05 | 512 | 6.432 % | 55.110 % | 0.504914 |
| pruned | params | budget_0.3 | 704 | 10.036 % | 7.875 % | 0.544428 * |
| pruned | params | budget_0.3 | 576 | 10.036 % | 42.511 % | 0.513790 * |
| pruned | params | budget_0.3 | 512 | 10.036 % | 55.715 % | 0.487649 * |
| pruned | params | budget_0.75 | 704 | 12.624 % | 8.272 % | 0.542382 * |
| pruned | params | budget_0.75 | 576 | 12.624 % | 42.909 % | 0.514758 * |
| pruned | params | budget_0.75 | 512 | 12.624 % | 56.112 % | 0.493430 |
| pruned | params | budget_1.0 | 704 | 13.809 % | 9.655 % | 0.535456 * |
| pruned | params | budget_1.0 | 576 | 13.809 % | 43.840 % | 0.503889 * |
| pruned | params | budget_1.0 | 512 | 13.809 % | 56.852 % | 0.477658 |
| pruned | params | budget_1.5 | 704 | 15.961 % | 11.566 % | 0.526549 * |
| pruned | params | budget_1.5 | 576 | 15.961 % | 45.141 % | 0.492906 * |
| pruned | params | budget_1.5 | 512 | 15.961 % | 57.894 % | 0.466306 |
| pruned | params | budget_3.0 | 704 | 20.262 % | 15.764 % | 0.501698 * |
| pruned | params | budget_3.0 | 576 | 20.262 % | 47.806 % | 0.462720 * |
| pruned | params | budget_3.0 | 512 | 20.262 % | 59.978 % | 0.429393 |
| pruned | params | budget_5.0 | 704 | 24.336 % | 19.137 % | 0.461040 * |
| pruned | params | budget_5.0 | 576 | 24.336 % | 50.081 % | 0.421178 * |
| pruned | params | budget_5.0 | 512 | 24.336 % | 61.805 % | 0.384507 * |
| pruned | params | budget_7.5 | 704 | 28.177 % | 23.801 % | 0.417424 * |
| pruned | params | budget_7.5 | 576 | 28.177 % | 52.996 % | 0.373844 * |
| pruned | params | budget_7.5 | 512 | 28.177 % | 64.053 % | 0.335604 |

