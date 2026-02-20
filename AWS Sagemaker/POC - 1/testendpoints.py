# Test Endpoints
import boto3, io

# --- EDIT THESE ---
bucket = "amazon-sagemaker-980377841215-us-east-1-4x8zcnzje7zs4n"
val_key = "churn-xgb-demo/processed/validation.csv"           # S3 key to your processed validation.csv
# Use the actual endpoint name that was created in cell ch6ngwvd79jcmf
endpoint_name_to_use = "endpoint-47edc640"  # This is the endpoint created earlier

s3 = boto3.client("s3")
runtime = boto3.client("sagemaker-runtime")

# Download a small sample of validation.csv from S3
obj = s3.get_object(Bucket=bucket, Key=val_key)
sample = obj["Body"].read(1024 * 1024).decode("utf-8").strip().splitlines()  # read up to 1 MB

# Take the first non-empty line
first_line = next(line for line in sample if line.strip())
parts = first_line.split(",")

# Drop the label (first column), keep features only
features = parts[1:]

# Convert boolean strings to numeric values (XGBoost expects numeric input)
features_numeric = []
for feature in features:
    if feature.lower() == "true":
        features_numeric.append("1")
    elif feature.lower() == "false":
        features_numeric.append("0")
    else:
        features_numeric.append(feature)

payload_csv = ",".join(features_numeric)

resp = runtime.invoke_endpoint(
    EndpointName=endpoint_name_to_use,
    ContentType="text/csv",
    Body=payload_csv
)
print("Single-row prediction (probability):", resp["Body"].read().decode("utf-8"))