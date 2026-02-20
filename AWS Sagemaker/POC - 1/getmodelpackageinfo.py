# Get model package information
model_package_arn = 'arn:aws:sagemaker:us-east-1:980377841215:model-package/churn-xgb-model-group/1'

response = sagemaker_client.describe_model_package(
    ModelPackageName=model_package_arn
)

print("Model Package Information:")
print(f"Status: {response.get('ModelPackageStatus')}")
print(f"Creation Time: {response.get('CreationTime')}")

# Extract container information if available
inference_spec = response.get("InferenceSpecification", {})
containers = inference_spec.get("Containers", [])

if containers:
    print("\nContainer Information:")
    for i, container in enumerate(containers):
        print(f"Container {i+1}:")
        print(f"  Image: {container.get('Image')}")
        print(f"  Model Data URL: {container.get('ModelDataUrl')}")
else:
    print("\nNo container information found. You may need to specify custom containers.")