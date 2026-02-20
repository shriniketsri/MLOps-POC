import boto3, io

s3 = boto3.client("s3")
bucket = "amazon-sagemaker-980377841215-us-east-1-4x8zcnzje7zs4n"
val_key = "MlOps/processed/validation.csv"

obj = s3.get_object(Bucket=bucket, Key=val_key)
sample = obj["Body"].read(512*1024).decode("utf-8").strip().splitlines()  # read some lines

first = next(l for l in sample if l.strip())
parts = first.split(",")
features_only = ",".join(parts[1:])  # drop label

rt = boto3.client("sagemaker-runtime")
resp = rt.invoke_endpoint(
    EndpointName="ops-risk-endpoint",
    ContentType="text/csv",
    Body=features_only
)
print("Predicted incident risk (0-1):", resp["Body"].read().decode("utf-8"))