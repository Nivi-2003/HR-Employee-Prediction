import json
import boto3
from datetime import datetime

# Initialize AWS clients
sagemaker_runtime = boto3.client('runtime.sagemaker', region_name='ap-southeast-2')
dynamodb = boto3.resource('dynamodb', region_name='ap-southeast-2')

# YOUR ENDPOINT NAME - ALREADY UPDATED!
ENDPOINT_NAME = 'sagemaker-scikit-learn-2025-10-29-07-04-00-944'
TABLE_NAME = 'employee-predictions'

def lambda_handler(event, context):
    # CORS headers
    headers = {
        "Access-Control-Allow-Origin": "*",
        "Access-Control-Allow-Headers": "Content-Type",
        "Access-Control-Allow-Methods": "POST, OPTIONS"
    }
    
    # Handle CORS preflight
    if event.get('httpMethod') == 'OPTIONS':
        return {
            'statusCode': 200,
            'headers': headers,
            'body': json.dumps({'message': 'CORS preflight successful'})
        }
    
    try:
        # Parse request
        print(" Received request")
        body = json.loads(event['body'])
        employee_id = body.get('employee_id', f"emp-{int(datetime.now().timestamp())}")
        model_input = body['model_input']
        
        print(f" Processing employee: {employee_id}")
        
        # Convert to SageMaker format
        sagemaker_payload = {key: [value] for key, value in model_input.items()}
        
        print(f" Calling SageMaker endpoint: {ENDPOINT_NAME}")
        
        # Call SageMaker
        response = sagemaker_runtime.invoke_endpoint(
            EndpointName=ENDPOINT_NAME,
            ContentType='application/json',
            Body=json.dumps(sagemaker_payload)
        )
        
        # Parse response
        result = json.loads(response['Body'].read().decode())
        print(f"Prediction received: {result}")
        
        prediction = result['predictions'][0]
        probabilities = result['probabilities'][0]
        
        prediction_result = 'Leave' if prediction == 1 else 'Stay'
        confidence_stay = round(probabilities[0], 4)
        confidence_leave = round(probabilities[1], 4)
        
        # Save to DynamoDB
        try:
            table = dynamodb.Table(TABLE_NAME)
            table.put_item(Item={
                'employee_id': employee_id,
                'prediction_result': prediction_result,
                'confidence_stay': str(confidence_stay),
                'confidence_leave': str(confidence_leave),
                'timestamp': datetime.now().isoformat(),
                'model_input': json.dumps(model_input)
            })
            print(f"Saved to DynamoDB")
        except Exception as db_error:
            print(f"DynamoDB save failed: {db_error}")
        
        # Return result
        return {
            'statusCode': 200,
            'headers': headers,
            'body': json.dumps({
                'predictions': [prediction],
                'probabilities': [probabilities],
                'employee_id': employee_id,
                'prediction_result': prediction_result,
                'confidence_stay': confidence_stay,
                'confidence_leave': confidence_leave
            })
        }
        
    except Exception as e:
        print(f" Error: {str(e)}")
        return {
            'statusCode': 500,
            'headers': headers,
            'body': json.dumps({
                'error': str(e),
                'message': 'Prediction failed'
            })
        }