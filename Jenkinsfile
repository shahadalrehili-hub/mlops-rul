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

        stage('Tests') {
            steps {
                // Unit tests, release checks and monitor decisions on simulated streams (pytest)
                sh '''
                    . .venv/bin/activate
                    mkdir -p build
                    python -m pytest --junitxml=build/test-results.xml
                '''
            }
            post {
                always {
                    junit 'build/test-results.xml'
                }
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
