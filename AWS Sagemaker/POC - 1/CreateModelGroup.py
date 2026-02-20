# Title: CreateModelGroup

import sagemaker
import boto3
from sagemaker import image_uris
from sagemaker.model_metrics import MetricsSource, ModelMetrics

session = sagemaker.Session()
region = session.boto_region_name
role = sagemaker.get_execution_role()

# 1) Identify your TRAINED model artifact S3 URI and the XGBoost image you trained with
#    If you still have the Estimator object `xgb` in memory:
model_data_s3 = "s3://amazon-sagemaker-980377841215-us-east-1-4x8zcnzje7zs4n/churn-poc/output/sagemaker-xgboost-2026-02-16-08-16-32-412/output/model.tar.gz"
xgb_image_uri = image_uris.retrieve("xgboost", region, version="1.2-2")

print("Model data:", model_data_s3)
print("Image URI :", xgb_image_uri)

# 2) (Optional) Provide basic model metrics so the registry page shows useful info
#    If you logged eval metrics to S3, reference them here. Otherwise, you can skip.
#    Example placeholder (skip if you don't have):
model_metrics = None
# model_metrics = ModelMetrics(
#     model_statistics=MetricsSource(
#         s3_uri="s3://<bucket>/<prefix>/evaluation.json", # your eval artifact
#         content_type="application/json"
#     )
# )

# 3) Create or reuse a Model Package Group
mpg_name = "churn-xgb-model-group"

sm_client = boto3.client("sagemaker", region_name=region)
try:
    sm_client.create_model_package_group(
        ModelPackageGroupName=mpg_name,
        ModelPackageGroupDescription="Churn XGBoost models"
    )
    print("Created model package group:", mpg_name)
except sm_client.exceptions.ConflictException:
    print("Model package group already exists:", mpg_name)

# 4) Register the model package (version) in the group
create_params = {
    "ModelPackageGroupName": mpg_name,
    "ModelPackageDescription": "Churn classifier with XGBoost",
    "InferenceSpecification": {
        "Containers": [{
            "Image": xgb_image_uri,
            "ModelDataUrl": model_data_s3
        }],
        "SupportedContentTypes": ["text/csv"],
        "SupportedResponseMIMETypes": ["text/csv", "application/json"]
    },
    "ModelApprovalStatus": "Approved"   # or "PendingManualApproval"
}

# Only add ModelMetrics if it's not None
if model_metrics is not None:
    create_params["ModelMetrics"] = model_metrics.to_dict()

create_resp = sm_client.create_model_package(**create_params)

model_package_arn = create_resp["ModelPackageArn"]
print("Registered model package:", model_package_arn)