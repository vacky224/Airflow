from airflow import DAG
from airflow.operators.python import PythonOperator
from datetime import datetime, timedelta  # Added timedelta import

def run_fare_prediction():
    import subprocess
    result = subprocess.run(
        ["/opt/mapr/spark/spark-3.5.2/bin/spark-submit", 
         "--master", "yarn", 
         "--num-executors", "2", 
         "--executor-memory", "2g", 
         "/home/mapr/spark/predict_fare.py"],
        capture_output=True,
        text=True,
        check=True
    )
    print(result.stdout)
    if result.stderr:
        raise Exception(f"Spark job failed: {result.stderr}")

default_args = {
    'owner': 'mapr',
    'start_date': datetime(2025, 8, 7),
    'retries': 1,
    'retry_delay': timedelta(minutes=5),  # Now valid due to import
}

dag = DAG(
    'taxi_fare_prediction',
    default_args=default_args,
    description='Predict taxi fare using Spark on a daily schedule',
    schedule_interval='@daily',
    catchup=False,
    max_active_runs=1,
)

run_task = PythonOperator(
    task_id='run_fare_prediction',
    python_callable=run_fare_prediction,
    dag=dag,
)
