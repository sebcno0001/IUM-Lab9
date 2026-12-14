pipeline {
    agent {
        docker {
            image 'ium-lab9:1.0'
            args '-u root'
        }
    }

    options {
        skipDefaultCheckout(true)
    }

    parameters {
        string(name: 'MAX_ITER', defaultValue: '1000', description: 'Maksymalna liczba iteracji modelu')
    }

    environment {
        DATA_PATH = 'data/wine.csv'
        TARGET_COLUMN = 'target'
        TEST_SIZE = '0.2'
        RANDOM_SEED = '42'
        MODEL_PATH = 'model.pkl'
        MODEL_TYPE = 'logistic_regression'
        MODEL_MAX_ITER = '1000'
    }

    stages {
        stage('Checkout') {
            steps {
                checkout scm
            }
        }

        stage('Build') {
            steps {
                sh 'uv venv'
                sh 'uv pip install -r requirements.txt'
            }
        }

        stage('Lint') {
            steps {
                sh 'uv run ruff format --check .'
                sh 'uv run ruff check .'
            }
        }

        stage('Test') {
            steps {
                sh 'uv run pytest'
            }
        }

        stage('Data prep') {
            steps {
                sh 'uv run python src/prepare_data.py'
            }
        }

        stage('Train') {
            steps {
                sh "uv run python src/train.py --max-iter ${params.MAX_ITER}"
            }
        }

        stage('Evaluate') {
            steps {
                sh 'uv run python src/evaluate.py --min-accuracy 0.9'
            }
        }
    }

    post {
        success {
            archiveArtifacts artifacts: 'model.pkl, metrics.json', fingerprint: true
        }
    }
}
