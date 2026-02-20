from sagemaker.inputs import TrainingInput
from sagemaker.estimator import Estimator
import sagemaker

session = sagemaker.Session()
role = sagemaker.get_execution_role()
region = session.boto_region_name

bucket = session.default_bucket()
prefix = "churn-poc/processed"

train_s3 = f"s3://{bucket}/{prefix}/train.csv"
val_s3   = f"s3://{bucket}/{prefix}/validation.csv"

xgb_image = sagemaker.image_uris.retrieve("xgboost", region, version="1.2-2")

xgb = Estimator(
    image_uri=xgb_image,
    role=role,
    instance_type="ml.m5.large",
    instance_count=1,
    output_path=f"s3://{bucket}/churn-poc/output",
    hyperparameters={
        "objective": "binary:logistic",
        "eval_metric": "auc",
        "num_round": 150
    }
)

xgb.fit({"train": train_s3, "validation": val_s3})