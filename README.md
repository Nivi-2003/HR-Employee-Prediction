# AWS Employee Attrition Prediction Project

This is a full-stack, serverless machine learning application that predicts employee attrition.
It is built entirely on AWS and follows the architecture described in the PDF guide.

## Architecture
1.  **Frontend:** An HTML/JS/CSS website hosted on **S3**.
2.  **API:** An **API Gateway** endpoint receives a POST request.
3.  **Backend:** A **Lambda** function parses the data.
4.  **ML Model:** The Lambda function invokes a **SageMaker** endpoint (hosting a Scikit-learn Random Forest model).
5.  **Database:** The prediction is saved in a **DynamoDB** table.

## How to Run
1.  Follow the step-by-step PDF to deploy the AWS infrastructure.
2.  Once deployed, get the **Invoke URL** from API Gateway.
3.  Paste that URL into the `index.html` file.
4.  Upload `index.html` to the S3 website bucket.