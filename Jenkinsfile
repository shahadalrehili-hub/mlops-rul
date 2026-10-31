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

        stage('Smoke test: model v1 and monitor') {
            steps {
                sh '''
                    . .venv/bin/activate
                    python examples/handoff_demo.py --data "$DATA_DIR" --results results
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
