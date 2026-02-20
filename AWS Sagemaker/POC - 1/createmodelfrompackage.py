# Create SageMaker model from model package
import uuid

model_name = f"model-{uuid.uuid4().hex[:8]}"

create_model_response = sagemaker_client.create_model(
    ModelName=model_name,
    Containers=[
        {
            "ModelPackageName": model_package_arn
        }
    ],
    ExecutionRoleArn=role
)

print(f"Model created: {model_name}")
print(f"Model ARN: {create_model_response['ModelArn']}")