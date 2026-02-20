from sagemaker.sklearn.model import SKLearnModel
from sagemaker import get_execution_role

role = get_execution_role()

# Define the SageMaker Model
sklearn_model = SKLearnModel(
    model_data=model_data_uri,
    role=role,
    entry_point='inference.py',
    source_dir='./code', # Directory containing inference.py and requirements.txt
    framework_version='1.2-1', # Specify the correct framework version
    py_version='py3' # Specify Python version if needed
)

# Deploy the model to a SageMaker Endpoint
predictor = sklearn_model.deploy(
    initial_instance_count=1,
    instance_type='ml.m5.xlarge' # Choose an appropriate instance type
)
