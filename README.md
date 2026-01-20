Title



From Raw Data to Privacy-Preserving Models: An End-to-End ML Pipeline



Problem



Predict total lifting strength (total\_lift) from athlete demographic data, while demonstrating:



data versioning



data quality impact



reproducibility



and differential privacy tradeoffs



Dataset Versions



v1 (raw): uncleaned survey and measurement data



v2 (cleaned): EDA-informed outlier removal, survey cleaning, and median imputation



Versioning is handled via Git-LFS.



Pipeline



EDA (v1)

Identified missing values, invalid survey responses, and extreme outliers.



Cleaning (v2)

Removed invalid records, cleaned survey fields, and imputed numeric values (excluding IDs).



Feature Engineering

Created total\_lift, consistent train/test splits for both versions.



Baseline Modeling

Linear regression with imputation inside a pipeline.



Differential Privacy

DP-SGD neural network using TensorFlow Privacy.



Results (Summary)

Dataset	Model	RMSE	R\_Sq	epsilon

v1	Linear	~681k	−9.6	—

v2	Linear	~146	~0.45	—

v2	DP-SGD	~152	—	0.90





Key Takeaways

Data quality dominates model performance.



Differential privacy introduces modest accuracy loss for strong privacy guarantees.



Reproducible pipelines matter more than algorithm choice.



