"""
Demo data for offline presentation mode.
Contains pre-built content about "Introduction to Artificial Intelligence"
so the project can be demonstrated without API keys or internet.
"""

DEMO_VIDEO_TITLE = "Introduction to Artificial Intelligence"

DEMO_TRANSCRIPT = """Welcome to this introductory lecture on Artificial Intelligence, commonly known as AI. In this video, we will explore the fundamental concepts of AI, its history, types, applications, and future prospects.

Artificial Intelligence is a branch of computer science that aims to create intelligent machines that can perform tasks that typically require human intelligence. These tasks include learning, reasoning, problem-solving, perception, and language understanding.

The history of AI dates back to 1956 when John McCarthy coined the term "Artificial Intelligence" at the Dartmouth Conference. Early AI research focused on symbolic reasoning and problem-solving. In the 1980s, expert systems became popular, and in the 1990s, machine learning started gaining momentum.

There are two main types of AI. The first is Narrow AI, also called Weak AI. Narrow AI is designed to perform a specific task. Examples include virtual assistants like Siri and Alexa, image recognition systems, and recommendation algorithms used by Netflix and YouTube. Narrow AI is the only type of AI that exists today.

The second type is General AI, also called Strong AI. General AI would have the ability to understand, learn, and apply knowledge across a wide range of tasks, similar to human intelligence. This type of AI does not exist yet and remains a goal for future research.

Machine Learning is a subset of AI that enables computers to learn from data without being explicitly programmed. There are three main types of machine learning. Supervised learning uses labeled training data to make predictions. Unsupervised learning finds hidden patterns in unlabeled data. Reinforcement learning learns through trial and error by receiving rewards or penalties.

Deep Learning is a subset of machine learning that uses artificial neural networks with multiple layers. These neural networks are inspired by the structure of the human brain. Deep learning has achieved remarkable results in image recognition, natural language processing, and game playing. Notable examples include AlphaGo defeating the world champion in the board game Go.

Natural Language Processing, or NLP, is another important area of AI. NLP enables computers to understand, interpret, and generate human language. Applications of NLP include chatbots, language translation, sentiment analysis, and text summarization. Recent advances in NLP, such as transformer models and large language models like GPT, have revolutionized the field.

Computer Vision is the field of AI that enables computers to interpret and understand visual information from the world. Applications include facial recognition, autonomous vehicles, medical image analysis, and quality control in manufacturing.

AI has numerous applications across various industries. In healthcare, AI assists in diagnosis, drug discovery, and personalized treatment plans. In finance, AI is used for fraud detection, algorithmic trading, and risk assessment. In education, AI powers adaptive learning platforms and automated grading systems. In transportation, AI enables self-driving cars and traffic optimization.

However, AI also raises important ethical considerations. These include bias in AI algorithms, job displacement due to automation, privacy concerns with facial recognition and surveillance, and the need for responsible AI development. It is crucial that AI systems are developed with fairness, transparency, and accountability.

The future of AI is promising. Emerging trends include edge AI, which brings AI processing to local devices, federated learning for privacy-preserving machine learning, explainable AI that makes AI decisions more transparent, and quantum AI that combines quantum computing with artificial intelligence.

In summary, Artificial Intelligence is a rapidly evolving field that has the potential to transform every aspect of our lives. Understanding the fundamentals of AI, including machine learning, deep learning, NLP, and computer vision, is essential for anyone looking to work in technology or understand the future of innovation. Thank you for watching this introductory lecture on AI."""

DEMO_SUMMARY = """This lecture provides a comprehensive introduction to Artificial Intelligence (AI), covering its definition, history, types, key subfields, applications, and ethical considerations.

AI is defined as a branch of computer science focused on creating machines capable of performing tasks that require human intelligence, such as learning, reasoning, and problem-solving. The field originated in 1956 when John McCarthy coined the term at the Dartmouth Conference.

The lecture distinguishes between Narrow AI (Weak AI), which handles specific tasks and is the only form that exists today, and General AI (Strong AI), which would match human-level intelligence but remains theoretical. Key subfields covered include Machine Learning (supervised, unsupervised, and reinforcement learning), Deep Learning using neural networks, Natural Language Processing (NLP), and Computer Vision.

AI applications span healthcare (diagnosis, drug discovery), finance (fraud detection, trading), education (adaptive learning), and transportation (autonomous vehicles). The lecture concludes by addressing ethical concerns such as algorithmic bias and job displacement, and highlights future trends including edge AI, federated learning, and quantum AI."""

DEMO_KEY_POINTS = [
    {
        "text": "AI is a branch of computer science that creates intelligent machines capable of human-like tasks such as learning, reasoning, and problem-solving.",
        "timestamp_sec": 14.5
    },
    {
        "text": "Two types of AI exist: Narrow AI (performs specific tasks, exists today) and General AI (human-level intelligence, still theoretical).",
        "timestamp_sec": 52.0
    },
    {
        "text": "Machine Learning has three types: Supervised Learning (labeled data), Unsupervised Learning (pattern discovery), and Reinforcement Learning (trial and error).",
        "timestamp_sec": 74.0
    },
    {
        "text": "Deep Learning uses multi-layered neural networks inspired by the human brain, achieving breakthroughs in image recognition and NLP.",
        "timestamp_sec": 98.0
    },
    {
        "text": "AI applications span healthcare, finance, education, and transportation, but raise ethical concerns about bias, privacy, and job displacement.",
        "timestamp_sec": 98.0
    }
]

DEMO_TOPICS = [
    {
        "title": "Artificial Intelligence",
        "description": "Artificial Intelligence is a branch of computer science that builds intelligent machines capable of performing tasks requiring human intelligence.",
        "key_terms": ["Computer Science", "John McCarthy", "Reasoning"],
        "timestamp_sec": 14.5,
        "timestamp": "00:14",
        "importance": "core"
    },
    {
        "title": "Narrow and General AI",
        "description": "Narrow AI (Weak AI) performs specific real-world tasks today, while General AI (Strong AI) aims for human-level intelligence across domains.",
        "key_terms": ["Weak AI", "Strong AI", "Specific Tasks"],
        "timestamp_sec": 52.0,
        "timestamp": "00:52",
        "importance": "core"
    },
    {
        "title": "Machine Learning",
        "description": "A subset of AI enabling computers to learn patterns from data via supervised, unsupervised, and reinforcement learning methods.",
        "key_terms": ["Supervised Learning", "Unsupervised", "Reinforcement"],
        "timestamp_sec": 74.0,
        "timestamp": "01:14",
        "importance": "core"
    },
    {
        "title": "Deep Learning & Neural Networks",
        "description": "Multi-layered artificial neural networks inspired by human brain structure for complex pattern recognition and game playing.",
        "key_terms": ["Neural Networks", "Multiple Layers", "AlphaGo"],
        "timestamp_sec": 98.0,
        "timestamp": "01:38",
        "importance": "core"
    },
    {
        "title": "Natural Language Processing & Computer Vision",
        "description": "AI fields allowing software to understand human language through NLP transformers and interpret visual scenes via computer vision.",
        "key_terms": ["NLP", "Computer Vision", "Transformers"],
        "timestamp_sec": 115.0,
        "timestamp": "01:55",
        "importance": "supporting"
    },
    {
        "title": "Ethical AI Considerations",
        "description": "Responsible AI development addresses algorithmic bias, job displacement, and privacy concerns through fairness, transparency, and accountability.",
        "key_terms": ["Algorithmic Bias", "Transparency", "Privacy"],
        "timestamp_sec": 135.0,
        "timestamp": "02:15",
        "importance": "supporting"
    }
]

# Sample timestamped segments for Demo Mode (mirrors Whisper segment output)
DEMO_SEGMENTS = [
    {
        "start_sec": 0.0,
        "end_sec": 14.5,
        "text": "Welcome to this introductory lecture on Artificial Intelligence, commonly known as AI. In this video, we will explore the fundamental concepts of AI, its history, types, applications, and future prospects."
    },
    {
        "start_sec": 14.5,
        "end_sec": 31.0,
        "text": "Artificial Intelligence is a branch of computer science that aims to create intelligent machines that can perform tasks that typically require human intelligence."
    },
    {
        "start_sec": 31.0,
        "end_sec": 52.0,
        "text": "The history of AI dates back to 1956 when John McCarthy coined the term Artificial Intelligence at the Dartmouth Conference."
    },
    {
        "start_sec": 52.0,
        "end_sec": 74.0,
        "text": "There are two main types of AI: Narrow AI, also called Weak AI, which performs specific tasks, and General AI, also called Strong AI, which remains theoretical."
    },
    {
        "start_sec": 74.0,
        "end_sec": 98.0,
        "text": "Machine Learning is a subset of AI that enables computers to learn from data without being explicitly programmed, including supervised, unsupervised, and reinforcement learning."
    },
    {
        "start_sec": 98.0,
        "end_sec": 115.0,
        "text": "Deep Learning uses artificial neural networks with multiple layers inspired by the structure of the human brain."
    },
    {
        "start_sec": 115.0,
        "end_sec": 135.0,
        "text": "Natural Language Processing or NLP enables computers to understand human language, while Computer Vision interprets visual information."
    },
    {
        "start_sec": 135.0,
        "end_sec": 155.0,
        "text": "Ethical AI considerations address algorithmic bias, privacy concerns, job displacement, fairness, and transparency in AI systems."
    },
    {
        "start_sec": 155.0,
        "end_sec": 168.0,
        "text": "Thank you for watching this introductory lecture on AI and don't forget to subscribe for our next video."
    }
]

DEMO_QUESTIONS = {
    "easy": [
        {
            "question": "What does AI stand for?",
            "option_a": "Automated Integration",
            "option_b": "Artificial Intelligence",
            "option_c": "Advanced Internet",
            "option_d": "Applied Informatics",
            "correct_answer": "B",
            "explanation": "AI stands for Artificial Intelligence, a branch of computer science that aims to create intelligent machines.",
            "source_timestamp_sec": 14.5
        },
        {
            "question": "Who coined the term 'Artificial Intelligence'?",
            "option_a": "Alan Turing",
            "option_b": "Elon Musk",
            "option_c": "John McCarthy",
            "option_d": "Bill Gates",
            "correct_answer": "C",
            "explanation": "John McCarthy coined the term 'Artificial Intelligence' in 1956 at the Dartmouth Conference.",
            "source_timestamp_sec": 31.0
        },
        {
            "question": "Which type of AI exists today?",
            "option_a": "General AI",
            "option_b": "Super AI",
            "option_c": "Narrow AI",
            "option_d": "Universal AI",
            "correct_answer": "C",
            "explanation": "Narrow AI (Weak AI), designed for specific tasks, is the only type of AI that exists today.",
            "source_timestamp_sec": 52.0
        },
        {
            "question": "What is Machine Learning?",
            "option_a": "A programming language",
            "option_b": "A type of computer hardware",
            "option_c": "A subset of AI that learns from data",
            "option_d": "A database management system",
            "correct_answer": "C",
            "explanation": "Machine Learning is a subset of AI that enables computers to learn from data without being explicitly programmed.",
            "source_timestamp_sec": 74.0
        },
        {
            "question": "Which of these is an example of Narrow AI?",
            "option_a": "A robot that can do everything a human can",
            "option_b": "Virtual assistants like Siri and Alexa",
            "option_c": "A machine with human consciousness",
            "option_d": "A computer that has emotions",
            "correct_answer": "B",
            "explanation": "Virtual assistants like Siri and Alexa are examples of Narrow AI designed to perform specific tasks.",
            "source_timestamp_sec": 52.0
        },
        {
            "question": "What year was the term 'Artificial Intelligence' first coined?",
            "option_a": "1945",
            "option_b": "1956",
            "option_c": "1970",
            "option_d": "2000",
            "correct_answer": "B",
            "explanation": "The term was coined in 1956 at the Dartmouth Conference by John McCarthy.",
            "source_timestamp_sec": 31.0
        },
        {
            "question": "What does NLP stand for in AI?",
            "option_a": "New Learning Protocol",
            "option_b": "Neural Logic Programming",
            "option_c": "Natural Language Processing",
            "option_d": "Network Layer Protocol",
            "correct_answer": "C",
            "explanation": "NLP stands for Natural Language Processing, which enables computers to understand and generate human language.",
            "source_timestamp_sec": 98.0
        }
    ],
    "medium": [
        {
            "question": "Which type of machine learning uses labeled training data?",
            "option_a": "Unsupervised Learning",
            "option_b": "Reinforcement Learning",
            "option_c": "Supervised Learning",
            "option_d": "Transfer Learning",
            "correct_answer": "C",
            "explanation": "Supervised learning uses labeled training data where the correct outputs are provided to train the model to make predictions.",
            "source_timestamp_sec": 74.0
        },
        {
            "question": "What is Deep Learning inspired by?",
            "option_a": "The solar system",
            "option_b": "The structure of the human brain",
            "option_c": "Mathematical equations",
            "option_d": "Computer processors",
            "correct_answer": "B",
            "explanation": "Deep Learning uses artificial neural networks inspired by the structure of the human brain.",
            "source_timestamp_sec": 98.0
        },
        {
            "question": "Which AI achievement is mentioned as a notable Deep Learning example?",
            "option_a": "Creating a social media platform",
            "option_b": "AlphaGo defeating the world Go champion",
            "option_c": "Building the first computer",
            "option_d": "Inventing the internet",
            "correct_answer": "B",
            "explanation": "AlphaGo, developed by DeepMind, defeated the world champion in the board game Go, demonstrating Deep Learning's capabilities.",
            "source_timestamp_sec": 98.0
        },
        {
            "question": "What is the difference between Narrow AI and General AI?",
            "option_a": "Narrow AI is faster than General AI",
            "option_b": "Narrow AI handles specific tasks while General AI would match human-level intelligence",
            "option_c": "General AI exists today but Narrow AI doesn't",
            "option_d": "They are the same thing",
            "correct_answer": "B",
            "explanation": "Narrow AI is designed for specific tasks and exists today, while General AI would have human-level intelligence across all domains but remains theoretical.",
            "source_timestamp_sec": 52.0
        },
        {
            "question": "Which industry uses AI for fraud detection?",
            "option_a": "Agriculture",
            "option_b": "Finance",
            "option_c": "Construction",
            "option_d": "Textile",
            "correct_answer": "B",
            "explanation": "In finance, AI is used for fraud detection, algorithmic trading, and risk assessment.",
            "source_timestamp_sec": 98.0
        },
        {
            "question": "What type of learning finds hidden patterns in unlabeled data?",
            "option_a": "Supervised Learning",
            "option_b": "Reinforcement Learning",
            "option_c": "Unsupervised Learning",
            "option_d": "Active Learning",
            "correct_answer": "C",
            "explanation": "Unsupervised learning finds hidden patterns and structures in unlabeled data without predefined correct outputs.",
            "source_timestamp_sec": 74.0
        },
        {
            "question": "Which of these is an application of Computer Vision?",
            "option_a": "Email filtering",
            "option_b": "Autonomous vehicles",
            "option_c": "Database management",
            "option_d": "File compression",
            "correct_answer": "B",
            "explanation": "Computer Vision enables autonomous vehicles to interpret and understand visual information from their surroundings.",
            "source_timestamp_sec": 98.0
        }
    ],
    "hard": [
        {
            "question": "How does Reinforcement Learning differ from Supervised Learning?",
            "option_a": "Reinforcement Learning uses labeled data while Supervised Learning uses rewards",
            "option_b": "Reinforcement Learning learns through trial and error with rewards/penalties instead of labeled data",
            "option_c": "Reinforcement Learning is faster than Supervised Learning",
            "option_d": "There is no difference",
            "correct_answer": "B",
            "explanation": "Reinforcement Learning learns through trial and error by receiving rewards or penalties, while Supervised Learning requires labeled training data with correct outputs.",
            "source_timestamp_sec": 74.0
        },
        {
            "question": "Why is algorithmic bias considered an ethical concern in AI?",
            "option_a": "Because algorithms are too slow",
            "option_b": "Because biased training data can lead to unfair or discriminatory AI decisions",
            "option_c": "Because algorithms use too much memory",
            "option_d": "Because algorithms are expensive to run",
            "correct_answer": "B",
            "explanation": "Algorithmic bias occurs when AI systems trained on biased data produce unfair outcomes, leading to discrimination in areas like hiring, lending, and law enforcement.",
            "source_timestamp_sec": 52.0
        },
        {
            "question": "What is the significance of transformer models in NLP?",
            "option_a": "They convert electricity",
            "option_b": "They revolutionized language understanding with models like GPT",
            "option_c": "They are used only for image processing",
            "option_d": "They replaced all previous AI models",
            "correct_answer": "B",
            "explanation": "Transformer models and large language models like GPT have revolutionized NLP by dramatically improving language understanding and generation capabilities.",
            "source_timestamp_sec": 98.0
        },
        {
            "question": "What is 'Edge AI' as mentioned in future AI trends?",
            "option_a": "AI used only at the edge of networks for security",
            "option_b": "AI processing brought to local devices instead of cloud servers",
            "option_c": "A new programming language for AI",
            "option_d": "AI that only works on edge cases",
            "correct_answer": "B",
            "explanation": "Edge AI brings AI processing to local devices, reducing latency and dependency on cloud servers while improving privacy.",
            "source_timestamp_sec": 98.0
        },
        {
            "question": "How does federated learning address privacy concerns in AI?",
            "option_a": "By encrypting all data permanently",
            "option_b": "By training models across decentralized devices without sharing raw data",
            "option_c": "By deleting all user data after training",
            "option_d": "By using only public data",
            "correct_answer": "B",
            "explanation": "Federated learning enables machine learning models to be trained across multiple decentralized devices while keeping the raw data local, thus preserving user privacy.",
            "source_timestamp_sec": 74.0
        },
        {
            "question": "Why is explainable AI (XAI) important for the future of AI development?",
            "option_a": "It makes AI faster",
            "option_b": "It makes AI decisions transparent and understandable to humans",
            "option_c": "It reduces the cost of AI",
            "option_d": "It makes AI smaller in size",
            "correct_answer": "B",
            "explanation": "Explainable AI makes AI decision-making processes transparent, which is crucial for trust, accountability, and regulatory compliance in critical applications.",
            "source_timestamp_sec": 14.5
        },
        {
            "question": "What combination does Quantum AI represent?",
            "option_a": "Quantum physics and biology",
            "option_b": "Quantum computing and artificial intelligence",
            "option_c": "Quantum mechanics and networking",
            "option_d": "Quantum theory and statistics",
            "correct_answer": "B",
            "explanation": "Quantum AI combines quantum computing with artificial intelligence, potentially enabling AI to solve complex problems exponentially faster than classical computers.",
            "source_timestamp_sec": 14.5
        }
    ]
}


def get_demo_questions(difficulty="medium", count=5):
    """Get demo questions filtered by difficulty and count."""
    if difficulty == "mixed":
        # Mix from all difficulties
        all_qs = []
        for diff in ["easy", "medium", "hard"]:
            all_qs.extend(DEMO_QUESTIONS.get(diff, []))
        return all_qs[:count]
    
    questions = DEMO_QUESTIONS.get(difficulty, DEMO_QUESTIONS["medium"])
    return questions[:count]
