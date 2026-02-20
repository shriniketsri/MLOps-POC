import boto3, json

endpoint_name = "sagemaker-scikit-learn-2026-02-16-05-27-55-941"
runtime = boto3.client("sagemaker-runtime")

payload = { "instances": [[5.1, 3.5, 1.4, 0.2]] }
resp = runtime.invoke_endpoint(
    EndpointName=endpoint_name,
    ContentType="application/json",
    Body=json.dumps(payload),
)
print(resp["Body"].read().decode("utf-8"))