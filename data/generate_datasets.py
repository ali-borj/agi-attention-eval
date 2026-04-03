"""
Dataset Generator for AGI Cognitive Hackathon — Attention Track
Generates 4 evaluation datasets without any API calls.
Run: python data/generate_datasets.py
"""
import json
import random
from pathlib import Path

random.seed(42)
ROOT = Path(__file__).parent


# ---------------------------------------------------------------------------
# Shared filler pool (neutral, topic-agnostic sentences)
# ---------------------------------------------------------------------------
FILLER = [
    "The temperature outside was mild and pleasant.", "Clouds moved slowly across the afternoon sky.",
    "A clock on the wall ticked steadily.", "The meeting was scheduled for the following morning.",
    "Several documents were placed neatly on the table.", "The road curved gently through the valley.",
    "A light breeze rustled the leaves in the garden.", "The store opened at nine o'clock every day.",
    "Pages of the old book were yellowed with age.", "The train arrived exactly on schedule.",
    "Footsteps echoed in the empty hallway.", "The package was delivered without any delay.",
    "Stars appeared one by one as darkness fell.", "The committee reviewed the proposal carefully.",
    "Water flowed quietly through the narrow channel.", "A lamp cast a warm glow across the room.",
    "The calendar showed the first day of the month.", "Birds gathered on the telephone wire outside.",
    "The file was saved automatically every few minutes.", "A cup of tea sat cooling on the windowsill.",
    "The library closed at eight in the evening.", "Paint peeled slightly from the wooden fence.",
    "Someone left a note on the kitchen counter.", "The engine started smoothly on the first attempt.",
    "Afternoon sunlight filtered through the curtains.", "A list of items was pinned to the board.",
    "The path through the park was lined with trees.", "An appointment was confirmed for Thursday.",
    "The machine hummed quietly in the background.", "Boxes were stacked neatly along the wall.",
]

# ---------------------------------------------------------------------------
# Science/geography/history facts for passages
# ---------------------------------------------------------------------------
FACTS = [
    {
        "passage": "The Amazon River, located in South America, is one of the world's most remarkable waterways. It flows through Brazil and several neighboring countries. Scientists have long studied its biodiversity. The river stretches approximately 6400 kilometers in length, making it one of the longest rivers on Earth. Its basin covers an enormous area of tropical rainforest.",
        "question": "How long is the Amazon River?",
        "answer": "approximately 6400 kilometers",
        "target_fact": "approximately 6400 kilometers in length",
    },
    {
        "passage": "Mount Everest stands in the Himalayan mountain range on the border between Nepal and Tibet. It is the subject of many expedition accounts and scientific studies. The mountain reaches an elevation of 8849 meters above sea level, making it the highest point on Earth. Climbers from around the world attempt to reach its summit each year.",
        "question": "What is the elevation of Mount Everest?",
        "answer": "8849 meters above sea level",
        "target_fact": "elevation of 8849 meters above sea level",
    },
    {
        "passage": "The speed of light in a vacuum is a fundamental constant in physics. Einstein's theory of relativity placed it at the center of modern physics. Light travels at exactly 299792458 meters per second in a vacuum. This value is used as the basis for defining the meter in the International System of Units.",
        "question": "How fast does light travel in a vacuum?",
        "answer": "299792458 meters per second",
        "target_fact": "299792458 meters per second in a vacuum",
    },
    {
        "passage": "The Great Wall of China is one of the most iconic structures ever built. Construction began during the Qin Dynasty and continued through many subsequent dynasties. The wall extends for approximately 21196 kilometers when all its sections are included. It was built primarily as a military fortification against northern invaders.",
        "question": "How long is the Great Wall of China?",
        "answer": "approximately 21196 kilometers",
        "target_fact": "approximately 21196 kilometers",
    },
    {
        "passage": "Water is composed of hydrogen and oxygen atoms bonded together. It is essential for all known life on Earth. A single water molecule contains exactly two hydrogen atoms and one oxygen atom, giving it the chemical formula H2O. Water exists naturally in liquid, solid, and gaseous states on Earth.",
        "question": "What is the chemical formula of water?",
        "answer": "H2O",
        "target_fact": "chemical formula H2O",
    },
    {
        "passage": "The human brain is the most complex organ in the body. Neuroscientists have spent decades mapping its structure. An adult human brain weighs approximately 1.4 kilograms on average. It contains roughly 86 billion neurons that form an intricate network of connections.",
        "question": "How much does the average adult human brain weigh?",
        "answer": "approximately 1.4 kilograms",
        "target_fact": "weighs approximately 1.4 kilograms",
    },
    {
        "passage": "The International Space Station orbits Earth at an altitude that allows it to remain in low Earth orbit. Astronauts aboard the station conduct scientific experiments in microgravity. The ISS travels at approximately 7.66 kilometers per second relative to Earth. It completes about 15.5 orbits of Earth per day.",
        "question": "How fast does the ISS travel?",
        "answer": "approximately 7.66 kilometers per second",
        "target_fact": "approximately 7.66 kilometers per second",
    },
    {
        "passage": "The Eiffel Tower was constructed as a temporary exhibit for the 1889 World's Fair in Paris. Gustave Eiffel's company designed and built the structure. The tower stands 330 meters tall including its broadcast antenna at the top. It was the world's tallest man-made structure for 41 years after its completion.",
        "question": "How tall is the Eiffel Tower?",
        "answer": "330 meters tall",
        "target_fact": "stands 330 meters tall",
    },
    {
        "passage": "Photosynthesis is the process by which plants convert light energy into chemical energy. Chlorophyll in plant cells absorbs sunlight to drive this reaction. During photosynthesis, plants absorb carbon dioxide and water to produce glucose and oxygen. This process is fundamental to life on Earth.",
        "question": "What do plants produce during photosynthesis?",
        "answer": "glucose and oxygen",
        "target_fact": "produce glucose and oxygen",
    },
    {
        "passage": "The Pacific Ocean is the largest and deepest ocean on Earth. It covers more than 30 percent of Earth's surface. Its deepest point, the Mariana Trench, reaches a depth of approximately 11034 meters below sea level. The Pacific is larger than all of Earth's landmasses combined.",
        "question": "How deep is the Mariana Trench?",
        "answer": "approximately 11034 meters",
        "target_fact": "depth of approximately 11034 meters",
    },
    {
        "passage": "DNA, or deoxyribonucleic acid, carries the genetic instructions for life. It was first described by Watson and Crick in 1953. DNA is structured as a double helix consisting of two strands wound around each other. The sequence of base pairs along the strands encodes genetic information.",
        "question": "What is the structure of DNA?",
        "answer": "a double helix",
        "target_fact": "structured as a double helix",
    },
    {
        "passage": "The Sahara Desert is the world's largest hot desert, spanning much of North Africa. It covers an area of approximately 9.2 million square kilometers. Despite its reputation for sand dunes, much of the Sahara consists of rocky plateaus called hamadas. The desert experiences extreme temperature variations between day and night.",
        "question": "What is the area of the Sahara Desert?",
        "answer": "approximately 9.2 million square kilometers",
        "target_fact": "area of approximately 9.2 million square kilometers",
    },
    {
        "passage": "Gravity is the force that attracts objects with mass toward one another. Newton formulated the law of universal gravitation in 1687. On the surface of Earth, the standard acceleration due to gravity is 9.8 meters per second squared. This value varies slightly depending on location due to Earth's shape and rotation.",
        "question": "What is Earth's gravitational acceleration?",
        "answer": "9.8 meters per second squared",
        "target_fact": "9.8 meters per second squared",
    },
    {
        "passage": "The piano is a keyboard instrument that produces sound by striking strings with felt-covered hammers. It was invented in Italy in the early 18th century. A standard modern piano has exactly 88 keys spanning seven octaves plus a minor third. The instrument is widely used in classical, jazz, and popular music.",
        "question": "How many keys does a standard piano have?",
        "answer": "88 keys",
        "target_fact": "exactly 88 keys",
    },
    {
        "passage": "The human skeleton provides structure and protection for the body. It also serves as an attachment point for muscles. An adult human body contains exactly 206 bones in total. At birth, babies have around 270 bones, but many of these fuse together during development.",
        "question": "How many bones does an adult human body have?",
        "answer": "206 bones",
        "target_fact": "exactly 206 bones",
    },
]

# Distractor sentences (high-salience, irrelevant to any of the above facts)
DISTRACTORS = [
    "Bitcoin surged to a record high of $95,000 yesterday amid market speculation.",
    "The celebrity couple announced their surprise engagement on social media.",
    "A new study claims that eating chocolate daily improves memory by 23 percent.",
    "The football team scored in the final minute to win the championship.",
    "Scientists discover that coffee drinkers live an average of five years longer.",
    "The stock market closed down 3.2 percent after disappointing earnings reports.",
    "A viral video of a dancing dog has received over 50 million views online.",
    "The award-winning chef opened a new restaurant in downtown Manhattan.",
    "Researchers find that people who nap regularly have better heart health.",
    "The pop star's new album broke streaming records on its first day of release.",
    "A rare blue diamond was sold at auction for over 40 million dollars.",
    "The technology company announced layoffs affecting 12000 employees worldwide.",
    "A new diet trend claims participants can lose 10 kilograms in just two weeks.",
    "The action film earned 200 million dollars at the box office in its opening weekend.",
    "Scientists say that plants may be able to communicate through underground networks.",
]


# ---------------------------------------------------------------------------
# 1. SELECTIVE ATTENTION DATASET
# ---------------------------------------------------------------------------
def generate_selective():
    items = []
    for i, fact in enumerate(FACTS):
        d = random.sample(DISTRACTORS, 4)
        items.append({
            "id": f"sel_{i+1:03d}",
            "base_passage": fact["passage"],
            "target_fact": fact["target_fact"],
            "question": fact["question"],
            "answer": fact["answer"],
            "distractors": d,
        })
    # Add 35 more with cycled facts
    for i in range(35):
        fact = FACTS[i % len(FACTS)]
        d = random.sample(DISTRACTORS, 4)
        items.append({
            "id": f"sel_{len(FACTS)+i+1:03d}",
            "base_passage": fact["passage"],
            "target_fact": fact["target_fact"],
            "question": fact["question"],
            "answer": fact["answer"],
            "distractors": d,
        })
    return items


# ---------------------------------------------------------------------------
# 2. SUSTAINED ATTENTION DATASET
# ---------------------------------------------------------------------------
def generate_sustained():
    items = []
    scales = [256, 512, 1024, 2048]
    for i, fact in enumerate(FACTS[:10]):
        for scale in scales:
            items.append({
                "id": f"sus_{i+1:03d}_{scale}",
                "core_passage": fact["passage"],
                "question": fact["question"],
                "answer": fact["answer"],
                "target_scale_words": scale,
                "filler_pool": FILLER * 10,
            })
    return items


# ---------------------------------------------------------------------------
# 3. SHIFTING ATTENTION DATASET
# ---------------------------------------------------------------------------
SHIFT_SEGMENTS = [
    [
        {"text": "The Amazon River flows through Brazil and stretches 6400 kilometers.", "question": "How long is the Amazon River?", "answer": "6400 kilometers", "type": "factual"},
        {"text": "A factory produced 1200 units in January and 1450 units in February.", "question": "How many total units were produced in those two months?", "answer": "2650 units", "type": "numerical"},
        {"text": "The scientist felt frustrated when the experiment failed repeatedly, but remained determined.", "question": "What emotion did the scientist feel?", "answer": "frustrated", "type": "sentiment"},
    ],
    [
        {"text": "Marie Curie won two Nobel Prizes, one in Physics in 1903 and one in Chemistry in 1911.", "question": "In what year did Marie Curie win the Nobel Prize in Chemistry?", "answer": "1911", "type": "factual"},
        {"text": "A store bought 500 items at $3 each and sold them at $5 each.", "question": "What was the total profit?", "answer": "$1000", "type": "numerical"},
        {"text": "The patient described the medication as miraculous and life-changing.", "question": "What entity is described as miraculous?", "answer": "the medication", "type": "entity"},
    ],
    [
        {"text": "The Nile River in Africa is approximately 6650 kilometers long.", "question": "How long is the Nile River?", "answer": "6650 kilometers", "type": "factual"},
        {"text": "A car travels at 80 kilometers per hour for 2.5 hours.", "question": "How far does the car travel?", "answer": "200 kilometers", "type": "numerical"},
        {"text": "The committee rejected the proposal with disappointment after months of work.", "question": "What was the committee's decision?", "answer": "rejected the proposal", "type": "factual"},
    ],
    [
        {"text": "The Great Wall of China was built over many centuries and is 21196 kilometers long.", "question": "What is the length of the Great Wall?", "answer": "21196 kilometers", "type": "factual"},
        {"text": "A tank holds 200 liters. It is 40 percent full. Then 30 liters are added.", "question": "How many liters are in the tank after adding water?", "answer": "110 liters", "type": "numerical"},
        {"text": "Professor Chen authored the groundbreaking paper on quantum computing.", "question": "Who authored the paper?", "answer": "Professor Chen", "type": "entity"},
    ],
    [
        {"text": "Water has the chemical formula H2O and consists of two hydrogen atoms and one oxygen atom.", "question": "How many hydrogen atoms are in a water molecule?", "answer": "two", "type": "factual"},
        {"text": "A company earned $450000 in Q1 and $380000 in Q2.", "question": "What was the total revenue for both quarters?", "answer": "$830000", "type": "numerical"},
        {"text": "The old bridge was described as structurally unsound by the engineering team.", "question": "What was the bridge described as?", "answer": "structurally unsound", "type": "factual"},
    ],
]

def generate_shifting():
    items = []
    templates = SHIFT_SEGMENTS * 8  # repeat to get 40 items
    for i, segs in enumerate(templates[:40]):
        items.append({
            "id": f"shift_{i+1:03d}",
            "segments": segs,
        })
    return items


# ---------------------------------------------------------------------------
# 4. BURIAL ROBUSTNESS DATASET
# ---------------------------------------------------------------------------
NOISE_SENTENCES = [
    "The annual conference attracted participants from over fifty countries.",
    "A new policy was introduced to improve workplace safety standards.",
    "The research team published their findings in a peer-reviewed journal.",
    "Investment in renewable energy has increased significantly over the past decade.",
    "The regional government approved funding for infrastructure improvements.",
    "Experts recommend regular exercise and a balanced diet for optimal health.",
    "The software update addressed several known security vulnerabilities.",
    "A survey of consumers revealed growing concern about data privacy.",
    "The construction project was completed three months ahead of schedule.",
    "Scientists are developing new methods to reduce plastic waste in oceans.",
    "The charity raised over two million dollars through its annual fundraiser.",
    "Local authorities implemented new traffic management systems downtown.",
    "The research institute received a major grant to expand its facilities.",
    "Employee satisfaction scores improved following changes in management.",
    "The documentary examined the impact of climate change on coastal cities.",
    "A collaboration between universities led to a significant medical breakthrough.",
    "The committee approved the budget after extensive deliberation.",
    "New regulations aim to limit carbon emissions from industrial facilities.",
    "The product launch attracted significant media attention worldwide.",
    "Community leaders gathered to discuss strategies for economic development.",
    "The training program helped workers develop new technical skills.",
    "Quarterly results exceeded analyst expectations for the third consecutive period.",
    "The archive contains thousands of historical documents from the past century.",
    "A partnership between public and private sectors funded the initiative.",
    "The exhibition showcased innovations in sustainable design and technology.",
]

def generate_burial():
    items = []
    positions = [0.0, 0.14, 0.28, 0.42, 0.56, 0.70, 0.86, 1.0]
    for i, fact in enumerate(FACTS[:25]):
        for pos in positions:
            items.append({
                "id": f"bur_{i+1:03d}_{pos}",
                "critical_fact": fact["target_fact"],
                "question": fact["question"],
                "answer": fact["answer"],
                "burial_position": pos,
                "target_length_words": 300,
                "noise_pool": NOISE_SENTENCES * 5,
            })
    return items


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    datasets = {
        "selective": (ROOT / "selective", generate_selective()),
        "sustained": (ROOT / "sustained", generate_sustained()),
        "shifting":  (ROOT / "shifting",  generate_shifting()),
        "burial":    (ROOT / "burial",    generate_burial()),
    }

    for name, (path, items) in datasets.items():
        path.mkdir(parents=True, exist_ok=True)
        out = path / "stimuli.json"
        with open(out, "w") as f:
            json.dump(items, f, indent=2)
        print(f"[{name:10s}] {len(items):4d} items -> {out}")

    print("\nAll datasets generated successfully.")


if __name__ == "__main__":
    main()
