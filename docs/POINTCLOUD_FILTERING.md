# Point Cloud Filtering Guide

Recommended preprocessing steps for RealSense depth captures:
1. Remove NaN/zero-depth points beyond sensor valid range ($0.3\text{m} - 3.5\text{m}$).
2. Apply voxel grid downsampling ($\text{voxel\_size} = 0.01\text{m}$).
3. Filter statistical outliers ($k = 20$ neighbors, $\sigma = 2.0$).
