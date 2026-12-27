# Module 06: MLOps & Experiment Tracking - Learning Resources

## Overview
This document provides a curated list of resources to deepen your understanding of MLOps concepts, tools, and best practices covered in this module.

---

## 📚 Essential Reading

### Books

1. **"Introducing MLOps"** by Mark Treveil et al.
   - Comprehensive guide to MLOps practices
   - Real-world case studies
   - Tool recommendations
   - [O'Reilly](https://www.oreilly.com/library/view/introducing-mlops/9781492083283/)

2. **"Machine Learning Design Patterns"** by Valliappa Lakshmanan, Sara Robinson, Michael Munn
   - Design patterns for production ML systems
   - Best practices from Google
   - [O'Reilly](https://www.oreilly.com/library/view/machine-learning-design/9781098115777/)

3. **"Building Machine Learning Powered Applications"** by Emmanuel Ameisen
   - End-to-end ML product development
   - Practical deployment strategies
   - [O'Reilly](https://www.oreilly.com/library/view/building-machine-learning/9781492045106/)

4. **"Reliable Machine Learning"** by Cathy Chen, Niall Murphy, et al.
   - SRE principles for ML systems
   - Production reliability patterns
   - [O'Reilly](https://www.oreilly.com/library/view/reliable-machine-learning/9781098106218/)

### Research Papers

1. **"Hidden Technical Debt in Machine Learning Systems"** (2015)
   - Identifies ML-specific technical debt
   - Essential reading for MLOps practitioners
   - [NeurIPS](https://papers.nips.cc/paper/2015/file/86df7dcfd896fcaf2674f757a2463eba-Paper.pdf)

2. **"Machine Learning: The High-Interest Credit Card of Technical Debt"** (2014)
   - Google's experience with ML technical debt
   - [Google Research](https://research.google/pubs/pub43146/)

3. **"Model Cards for Model Reporting"** (2019)
   - Framework for model documentation
   - Transparency and accountability
   - [arXiv](https://arxiv.org/abs/1810.03993)

4. **"Data Cascades in High-Stakes AI"** (2021)
   - Importance of data quality in ML systems
   - [ACM CHI](https://dl.acm.org/doi/10.1145/3411764.3445518)

---

## 🛠️ Tools & Platforms

### Experiment Tracking

1. **MLflow**
   - [Documentation](https://mlflow.org/docs/latest/index.html)
   - [GitHub](https://github.com/mlflow/mlflow)
   - [Tutorials](https://mlflow.org/docs/latest/tutorials-and-examples/index.html)
   - Open-source, platform-agnostic

2. **Weights & Biases**
   - [Documentation](https://docs.wandb.ai/)
   - [Tutorials](https://wandb.ai/site/tutorials)
   - [Blog](https://wandb.ai/fully-connected)
   - Great visualization and collaboration features

3. **Neptune.ai**
   - [Documentation](https://docs.neptune.ai/)
   - [Examples](https://docs.neptune.ai/examples/)
   - Metadata management focused

### Feature Stores

1. **Feast**
   - [Documentation](https://docs.feast.dev/)
   - [GitHub](https://github.com/feast-dev/feast)
   - [Tutorials](https://docs.feast.dev/tutorials/tutorials-overview)
   - Open-source, cloud-agnostic

2. **Tecton**
   - [Documentation](https://docs.tecton.ai/)
   - [Blog](https://www.tecton.ai/blog/)
   - Enterprise feature platform

3. **Hopsworks**
   - [Documentation](https://docs.hopsworks.ai/)
   - [Tutorials](https://docs.hopsworks.ai/latest/tutorials/)
   - Complete ML platform

### Model Serving

1. **NVIDIA Triton**
   - [Documentation](https://docs.nvidia.com/triton-inference-server/)
   - [GitHub](https://github.com/triton-inference-server/server)
   - Serves ONNX, PyTorch and TensorFlow models

2. **TensorFlow Serving**
   - [Documentation](https://www.tensorflow.org/tfx/guide/serving)
   - [GitHub](https://github.com/tensorflow/serving)
   - TensorFlow model serving

3. **NVIDIA Triton Inference Server**
   - [Documentation](https://docs.nvidia.com/deeplearning/triton-inference-server/)
   - [GitHub](https://github.com/triton-inference-server/server)
   - Multi-framework support

4. **KServe (formerly KFServing)**
   - [Documentation](https://kserve.github.io/website/)
   - [GitHub](https://github.com/kserve/kserve)
   - Kubernetes-native model serving

### CI/CD for ML

1. **GitHub Actions**
   - [ML Workflows](https://github.com/machine-learning-apps/actions-ml-cicd)
   - [Documentation](https://docs.github.com/en/actions)

2. **GitLab CI/CD**
   - [Documentation](https://docs.gitlab.com/ee/ci/)
   - [ML Use Cases](https://about.gitlab.com/blog/2021/05/17/ci-cd-with-ml/)

3. **DVC (Data Version Control)**
   - [Documentation](https://dvc.org/doc)
   - [GitHub](https://github.com/iterative/dvc)
   - Data and model versioning

---

## 🎓 Online Courses

### Free Courses

1. **Made With ML - MLOps Course**
   - [Course Link](https://madewithml.com/)
   - Comprehensive, practical MLOps
   - Free and open-source

2. **Full Stack Deep Learning**
   - [Course Link](https://fullstackdeeplearning.com/)
   - Production ML systems
   - Free lectures and materials

3. **MLOps.org Resources**
   - [Website](https://ml-ops.org/)
   - Community-driven resources
   - Best practices and patterns

4. **Google Cloud MLOps**
   - [Course](https://cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning)
   - MLOps maturity model
   - Architecture patterns

### Paid Courses

1. **Machine Learning Engineering for Production (MLOps) Specialization**
   - [Coursera - DeepLearning.AI](https://www.coursera.org/specializations/machine-learning-engineering-for-production-mlops)
   - Andrew Ng's MLOps course
   - 4-course specialization

2. **MLOps | Machine Learning Operations Specialization**
   - [Coursera - Duke University](https://www.coursera.org/specializations/mlops-machine-learning-duke)
   - Practical MLOps implementation

3. **Practical MLOps: Operationalizing Machine Learning**
   - [LinkedIn Learning](https://www.linkedin.com/learning/practical-mlops-operationalizing-machine-learning)
   - Hands-on MLOps practices

---

## 📝 Blogs & Articles

### Company Engineering Blogs

1. **Netflix TechBlog - ML Infrastructure**
   - [Blog](https://netflixtechblog.com/)
   - Search for: "ML", "experimentation", "A/B testing"
   - Real-world scale challenges

2. **Uber Engineering - Michelangelo**
   - [Blog](https://www.uber.com/blog/engineering/)
   - ML platform architecture
   - Feature store implementation

3. **Airbnb Engineering**
   - [Blog](https://medium.com/airbnb-engineering)
   - ML infrastructure posts
   - Experimentation platform

4. **LinkedIn Engineering**
   - [Blog](https://engineering.linkedin.com/)
   - Production ML at scale

5. **Spotify Engineering**
   - [Blog](https://engineering.atspotify.com/)
   - ML platform and recommendations

### Individual Blogs

1. **Eugene Yan - Applied ML**
   - [Blog](https://eugeneyan.com/)
   - Practical ML engineering insights
   - System design for ML

2. **Chip Huyen - ML Systems**
   - [Blog](https://huyenchip.com/blog/)
   - Production ML best practices
   - Author of "Designing Machine Learning Systems"

3. **MLOps Community**
   - [Website](https://mlops.community/)
   - Community resources
   - Podcasts and videos

---

## 🎥 Video Content

### YouTube Channels

1. **MLOps Community**
   - [Channel](https://www.youtube.com/@mlopscommunity)
   - Talks and tutorials
   - Community meetups

2. **Weights & Biases**
   - [Channel](https://www.youtube.com/@WeightsBiases)
   - MLOps tutorials
   - Expert interviews

3. **Neptune.ai**
   - [Channel](https://www.youtube.com/@neptune_ai)
   - ML experiment tracking
   - Best practices

### Conference Talks

1. **MLOps World**
   - [Website](https://mlopsworld.com/)
   - Annual conference
   - Recorded sessions available

2. **Applied ML Summit**
   - [Past talks](https://www.youtube.com/c/AppliedMLSummit)
   - Production ML challenges

3. **MLSys Conference**
   - [Proceedings](https://mlsys.org/)
   - Academic research on ML systems

---

## 🧪 Hands-On Practice

### Interactive Tutorials

1. **MLflow Examples**
   - [GitHub](https://github.com/mlflow/mlflow/tree/master/examples)
   - Ready-to-run examples
   - Multiple frameworks

2. **Feast Tutorials**
   - [Feast Quickstart](https://docs.feast.dev/getting-started/quickstart)
   - [Workshop Materials](https://github.com/feast-dev/feast-workshop)

3. **DVC Tutorials**
   - [Get Started](https://dvc.org/doc/start)
   - [Use Cases](https://dvc.org/doc/use-cases)

### Sample Projects

1. **Full Stack ML Project Template**
   - [GitHub](https://github.com/full-stack-deep-learning/fsdl-text-recognizer-2022)
   - Complete MLOps setup
   - Best practices

2. **MLOps-Basics**
   - [GitHub](https://github.com/graviraja/MLOps-Basics)
   - Step-by-step MLOps implementation
   - 10-week curriculum

3. **Awesome MLOps**
   - [GitHub](https://github.com/visenger/awesome-mlops)
   - Curated list of MLOps resources
   - Tools and frameworks

---

## 📊 Case Studies

### Industry Case Studies

1. **Uber - Michelangelo: ML Platform**
   - [Article](https://www.uber.com/blog/michelangelo-machine-learning-platform/)
   - End-to-end ML platform
   - Scale: thousands of models

2. **Netflix - ML Infrastructure**
   - [Various posts](https://netflixtechblog.com/tagged/machine-learning)
   - Experimentation platform
   - Recommendation systems

3. **Airbnb - ML Infrastructure**
   - [Bighead: Airbnb's ML Platform](https://medium.com/airbnb-engineering/bighead-airbnbs-end-to-end-machine-learning-platform-8b08ea9f65e2)
   - Feature store: Zipline

4. **LinkedIn - Pro-ML: Production ML Infrastructure**
   - [Blog Post](https://engineering.linkedin.com/blog/2019/01/scaling-machine-learning-productivity-at-linkedin)
   - Feature store implementation

---

## 🔧 Tools Comparison

### Feature Store Comparison

| Feature | Feast | Tecton | Hopsworks | AWS Feature Store |
|---------|-------|--------|-----------|-------------------|
| **Type** | Open-source | Commercial | Open/Commercial | Cloud service |
| **Deployment** | Self-hosted | Managed | Self/Managed | AWS only |
| **Streaming** | Limited | Yes | Yes | Yes |
| **Transformation** | Limited | Rich | Rich | Limited |
| **Best For** | Getting started | Enterprise | Complete platform | AWS users |

### Experiment Tracking Comparison

| Feature | MLflow | W&B | Neptune.ai | Comet ML |
|---------|--------|-----|------------|----------|
| **Type** | Open-source | Commercial | Commercial | Commercial |
| **Self-hosted** | Yes | No | No | No |
| **Visualization** | Basic | Excellent | Good | Good |
| **Collaboration** | Limited | Excellent | Good | Good |
| **Best For** | Open-source needs | Teams | Metadata mgmt | Research teams |

---

## 🎯 Learning Path Recommendations

### Beginner Path (1-2 months)
1. Start with MLflow tutorials
2. Complete "Introducing MLOps" book
3. Build sample project with MLflow tracking
4. Learn basic CI/CD with GitHub Actions
5. Deploy simple model with Docker

### Intermediate Path (2-3 months)
1. Implement feature store with Feast
2. Build complete CI/CD pipeline for ML
3. Study "Machine Learning Design Patterns"
4. Implement A/B testing framework
5. Add monitoring and alerting

### Advanced Path (3-6 months)
1. Design ML platform architecture
2. Implement continuous training
3. Study tech company ML platform papers
4. Build custom MLOps tools
5. Optimize for scale and cost

---

## 🌐 Community & Forums

1. **MLOps Community Slack**
   - [Join](https://mlops.community/)
   - Active discussions
   - Job opportunities

2. **Reddit - r/mlops**
   - [Subreddit](https://www.reddit.com/r/mlops/)
   - Questions and discussions

3. **Stack Overflow**
   - Tags: `mlops`, `mlflow`, `kubeflow`
   - Technical Q&A

4. **LinkedIn Groups**
   - MLOps Community
   - Machine Learning Engineers

---

## 📈 Staying Current

### Newsletters

1. **MLOps Newsletter**
   - Weekly MLOps updates
   - Tool announcements

2. **The Batch by DeepLearning.AI**
   - Weekly AI news
   - Includes MLOps topics

3. **ML News by Andriy Burkov**
   - Weekly ML updates

### Podcasts

1. **MLOps.community Podcast**
   - Interviews with practitioners
   - Real-world experiences

2. **Practical AI**
   - Applied ML topics
   - Regular MLOps episodes

3. **The TWIML AI Podcast**
   - ML and AI news
   - Industry experts

---

## 🔍 Additional Topics to Explore

After mastering this module, consider exploring:

1. **Advanced Topics**
   - Model optimization (quantization, pruning)
   - Distributed training
   - Multi-model inference optimization
   - Real-time feature computation

2. **Specialized Domains**
   - MLOps for NLP
   - MLOps for Computer Vision
   - MLOps for Reinforcement Learning
   - Edge ML deployment

3. **Enterprise Concerns**
   - ML governance frameworks
   - Regulatory compliance (GDPR, CCPA)
   - Model explainability
   - Bias and fairness testing

---

## 📝 Recommended Study Schedule

### Week 1-2: Foundations
- MLflow tutorials
- Experiment tracking practice
- Read "Introducing MLOps" (Chapters 1-4)

### Week 3-4: Feature Engineering
- Feast tutorials
- Feature store implementation
- Read design patterns book

### Week 5-6: CI/CD
- Build CI/CD pipeline
- Automated testing
- Deployment automation

### Week 7-8: Production Deployment
- Model serving setup
- Monitoring implementation
- A/B testing framework

### Week 9-10: Best Practices
- Model governance
- Documentation
- Technical debt review

---

## 🎓 Certifications

Consider these certifications to validate your knowledge:

1. **TensorFlow Certificate**
   - [Google Developers](https://www.tensorflow.org/certificate)
   - Includes deployment topics

2. **AWS Certified Machine Learning - Specialty**
   - Includes MLOps on AWS

3. **Microsoft Azure AI Engineer Associate**
   - Azure ML and MLOps

4. **Google Cloud Professional Machine Learning Engineer**
   - Comprehensive ML engineering

---

## 📞 Getting Help

If you have questions while working through this module:

1. Check the lesson's exercises and examples
2. Review the official documentation for tools
3. Search Stack Overflow with specific error messages
4. Ask in the MLOps Community Slack
5. Review GitHub issues for the relevant tool

---

## ✨ Contributing

Found a great resource we missed? Please contribute:
- Submit a pull request with additions
- Ensure resources are relevant to MLOps
- Include brief description and why it's valuable

---

**Last Updated:** 2024-01-15

Happy Learning! 🚀
