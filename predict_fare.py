from pyspark.sql import SparkSession
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.regression import LinearRegression
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.sql.functions import col, when

# Initialize Spark session
spark = SparkSession.builder \
    .appName("TaxiFarePrediction") \
    .config("spark.sql.catalogImplementation", "hive") \
    .getOrCreate()

# Load data from CSV (adjust path as needed)
data_path = "/home/mapr/taxi_trips.csv"  # Local path; use "maprfs:///data/taxi_trips.csv" for MapR-FS
df = spark.read.csv(data_path, header=True, inferSchema=True)

# Cast pickup_date to timestamp for potential time-based features (optional)
df = df.withColumn("pickup_date", col("pickup_date").cast("timestamp"))

# Prepare features
# Convert store_and_fwd_flag to numeric (Y=1, N=0) using when/otherwise
df = df.withColumn("store_and_fwd_flag_numeric",
                   when(col("store_and_fwd_flag") == "Y", 1)
                   .when(col("store_and_fwd_flag") == "N", 0)
                   .otherwise(None).cast("integer"))

# Drop rows with null values in the new column
df = df.na.drop(subset=["store_and_fwd_flag_numeric"])

# Assemble features into a vector
assembler = VectorAssembler(
    inputCols=["trip_distance", "store_and_fwd_flag_numeric"],
    outputCol="features"
)
df = assembler.transform(df)

# Split data into training and test sets
train_data, test_data = df.randomSplit([0.8, 0.2], seed=42)

# Train a Linear Regression model
lr = LinearRegression(featuresCol="features", labelCol="fare_amount")
model = lr.fit(train_data)

# Make predictions
predictions = model.transform(test_data)

# Evaluate the model
evaluator = RegressionEvaluator(labelCol="fare_amount", predictionCol="prediction", metricName="rmse")
rmse = evaluator.evaluate(predictions)
print(f"Root Mean Squared Error (RMSE) on test data: {rmse}")

# Show some results
predictions.select("trip_id", "trip_distance", "store_and_fwd_flag", "fare_amount", "prediction").show()

# Save model (optional, for future use)
model.save("/home/mapr/models/taxi_fare_model")

# Stop Spark session
spark.stop()
