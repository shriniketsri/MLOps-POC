# Create endpoint configuration
endpoint_config_name = f"endpoint-config-{uuid.uuid4().hex[:8]}"

# Note: You may need to adjust the instance type based on your model requirements
instance_type = 'ml.m5.large'  # Adjust if needed

create_endpoint_config_response = sagemaker_client.create_endpoint_config(
    EndpointConfigName=endpoint_config_name,
    ProductionVariants=[
        {
            "VariantName": "primary",
            "ModelName": model_name,
            "InitialInstanceCount": 1,
            "InstanceType": instance_type,
            "InitialVariantWeight": 1.0
        }
    ]
)

print(f"Endpoint configuration created: {endpoint_config_name}")
print(f"Instance type: {instance_type}")