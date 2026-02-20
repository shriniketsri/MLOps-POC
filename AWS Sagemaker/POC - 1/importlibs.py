# Import required libraries
import boto3
from sagemaker import get_execution_role
from sagemaker.model import Model
import time

# Initialize SageMaker session and clients
sagemaker_client = boto3.client("sagemaker")
role = get_execution_role()
print(f"SageMaker Execution Role: {role}")