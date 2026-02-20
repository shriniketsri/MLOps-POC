#Create or Deploy endpoint
# Create endpoint
endpoint_name = f"endpoint-{uuid.uuid4().hex[:8]}"

create_endpoint_response = sagemaker_client.create_endpoint(
    EndpointName=endpoint_name,
    EndpointConfigName=endpoint_config_name
)

print(f"Endpoint creation started: {endpoint_name}")
print("Waiting for endpoint to be in service...")

# Wait for endpoint to be in service
waiter = sagemaker_client.get_waiter("endpoint_in_service")
waiter.wait(
    EndpointName=endpoint_name,
    WaiterConfig={
        "Delay": 30,
        "MaxAttempts": 60
    }
)

print(f"Endpoint {endpoint_name} is now in service!")