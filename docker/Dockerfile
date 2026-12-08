# T7-B training environment: Python 3.11 + Java 17 + Spark 3.5 (local mode) + Delta Lake + LightGBM + MLflow client
FROM python:3.11-slim-bookworm

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    JAVA_HOME=/usr/lib/jvm/java-17-openjdk-amd64 \
    PYTHONPATH=/app/src

RUN apt-get update \
 && apt-get install -y --no-install-recommends openjdk-17-jre-headless libgomp1 procps \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

# Download the Delta Lake jars once at build time so runs work offline and start fast
RUN python -c "import pyspark; from delta import configure_spark_with_delta_pip as c; \
s = c(pyspark.sql.SparkSession.builder.master('local[1]')).getOrCreate(); print('Spark', s.version); s.stop()"

COPY src /app/src
COPY config /app/config
COPY contracts /app/contracts
COPY tests /app/tests

CMD ["python", "-m", "fraud.pipeline", "--config", "config/paysim_sample.yaml"]
