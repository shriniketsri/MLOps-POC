from sagemaker.sklearn.model import SKLearnModel
from sagemaker import get_execution_role

role = get_execution_role()

# Define the SageMaker Model
sklearn_model = SKLearnModel(
    model_data="s3://amazon-sagemaker-980377841215-us-east-1-4x8zcnzje7zs4n/shared/model.tar.gz",
    entry_point='inference.py',
    source_dir='.', # Directory containing inference.py and requirements.txt
    framework_version='1.4-2', # Specify the correct framework version
    py_version='py3' # Specify Python version if needed
) 

# Deploy the model to a SageMaker Endpoint
predictor = sklearn_model.deploy(
    initial_instance_count=1,
    instance_type='ml.t2.medium' # Choose an appropriate instance type
)
