pipeline {
    agent any

    environment {
        PYTHON              = '/Library/Frameworks/Python.framework/Versions/3.13/bin/python3.13'
        DATA_DIR            = "${env.HOME}/mlops-data/raw"
        MLFLOW_TRACKING_URI = 'http://localhost:5001'
    }

    triggers {
        pollSCM('H/5 * * * *')
    }

    stages {
        stage('Setup environment') {
            steps {
                sh '''
                    "$PYTHON" -m venv .venv
                    . .venv/bin/activate
                    pip install --quiet --upgrade pip
                    pip install --quiet -r requirements-lock.txt
                '''
            }
        }

        stage('Smoke test: release model and monitor') {
            steps {
                // The release must load and the monitor must decide correctly:
                // no RETRAIN on an unchanged fleet, RETRAIN when new operating conditions appear.
                sh '''
                    . .venv/bin/activate
                    mkdir -p build
                    python -m p7.watch --data "$DATA_DIR" --models results/02_models/models --scenario none > build/watch_none.jsonl
                    python -m p7.watch --data "$DATA_DIR" --models results/02_models/models --scenario conditions > build/watch_conditions.jsonl
                    ! grep -q '"RETRAIN"' build/watch_none.jsonl
                    grep -q '"RETRAIN"' build/watch_conditions.jsonl
                    echo "Monitor decisions as expected"
                '''
            }
        }

        stage('Check production model in MLflow') {
            steps {
                sh '''
                    . .venv/bin/activate
                    python -m mlops.check_production
                '''
            }
        }
    }
}
