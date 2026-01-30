# src/Fundraising/06_generate_messaging.py
from typing import List, Dict
from datetime import datetime
from deepseek import DeepSeekAPI
from config_fundraising import load_config
from utils_fundraising import make_client, openai_retry, load_json, dump_json
import json

def generate_fundraising_messaging(
    client,
    model: str,
    *,
    candidate: str,
    party: str,
    office: str,
    state: str,
    topic: Dict,
    affinity: Dict,
    geo_plan: Dict
) -> List[Dict]:
    """
    Generate persuasive fundraising messaging for a topic across different channels and donor types
    """
    system = """You are a political fundraising messaging expert. Create compelling, persuasive fundraising content
    that resonates with different donor segments and channels. Be objective but persuasive, focusing on why this
    issue matters and why immediate support is crucial."""

    user = f"""
CANDIDATE: {candidate} ({party})
OFFICE: {office} of {state}
TOPIC: {topic['title']}
TOPIC SUMMARY: {topic['summary']}

DONOR SEGMENTS:
- In-State: {', '.join(geo_plan.get('in_state', ['Colorado residents']))}
- Out-of-State: {', '.join(geo_plan.get('out_of_state_hubs', ['National supporters']))}

DONOR PROFILE:
- Clusters: {', '.join(affinity.get('clusters', []))}
- Interests: {', '.join(affinity.get('interests', []))}
- Demographics: {json.dumps(affinity.get('sociodemo', {}))}

CHANNELS NEEDED:
1. EMAIL (longer form, more detailed)
2. FACEBOOK (medium length, engaging)
3. INSTAGRAM (short, visual-focused captions)
4. SMS/TEXT (very short, urgent)
5. TWITTER (concise, punchy)

For each channel, create TWO versions:
- One for IN-STATE donors (focus on local impact, community)
- One for OUT-OF-STATE donors (focus on national implications, values)

MESSAGING GUIDELINES:
- Be persuasive but authentic to {candidate}'s voice
- Include specific calls to action (donate, share, volunteer)
- Use urgency where appropriate
- Include concrete impacts and why it matters
- Tailor to the specific channel's best practices

Return JSON format:
{{
  "messages": [
    {{
      "donor_type": "in_state|out_of_state",
      "channel": "email|facebook|instagram|sms|twitter",
      "headline": "Attention-grabbing headline",
      "body": "Persuasive message body",
      "call_to_action": "Clear CTA",
      "tone": "urgent|inspiring|personal|factual",
      "length": "short|medium|long"
    }}
  ]
}}
"""

    response = client.chat_completion(
        model=model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user}
        ],
        response_format={"type": "json_object"},
        temperature=0.7
    )
    
    return json.loads(response)["messages"]

def generate_all_messaging():
    """Generate messaging for all high-priority topics"""
    cfg = load_config()
    client = make_client()
    
    # Use default model if not specified in config
    model = cfg.get("DEEPSEEK_MODEL", "deepseek-chat")
    
    # Load pipeline data
    topics = load_json("current_topics.json")["topics"]
    scores = load_json("topic_scores.json")
    affinities = load_json("donor_affinities.json")
    geo_targets = load_json("geo_channel_targets.json")
    
    all_messaging = []
    
    # Only generate for top 3 topics by activation score
    top_topics = sorted(zip(topics, scores, affinities, geo_targets), 
                       key=lambda x: x[1]['activation_score'], 
                       reverse=True)[:3]
    
    for topic, score, affinity, geo_plan in top_topics:
        print(f"Generating messaging for: {topic['title']} (Score: {score['activation_score']})")
        
        messages = generate_fundraising_messaging(
            client=client,
            model=model,
            candidate=cfg["CANDIDATE_NAME"],
            party=cfg["CANDIDATE_PARTY"],
            office=cfg["RACE_OFFICE"],
            state=cfg["RACE_STATE"],
            topic=topic,
            affinity=affinity,
            geo_plan=geo_plan
        )
        
        # Add metadata to each message
        for message in messages:
            message.update({
                "topic_title": topic["title"],
                "activation_score": score["activation_score"],
                "generated_at": datetime.now().isoformat()
            })
        
        all_messaging.extend(messages)
    
    return all_messaging

def organize_messaging_by_channel(messages: List[Dict]) -> Dict:
    """Organize messages by channel for easy access"""
    organized = {
        "email": {"in_state": [], "out_of_state": []},
        "facebook": {"in_state": [], "out_of_state": []},
        "instagram": {"in_state": [], "out_of_state": []},
        "sms": {"in_state": [], "out_of_state": []},
        "twitter": {"in_state": [], "out_of_state": []}
    }
    
    for msg in messages:
        channel = msg.get("channel")
        donor_type = msg.get("donor_type")
        if channel in organized and donor_type in organized[channel]:
            organized[channel][donor_type].append(msg)
    
    return organized

if __name__ == "__main__":
    print("🎯 Generating fundraising messaging for top topics...")
    
    try:
        messaging = generate_all_messaging()
        organized = organize_messaging_by_channel(messaging)
        
        dump_json(messaging, "fundraising_messaging.json")
        dump_json(organized, "messaging_by_channel.json")
        
        print(f"✅ Generated {len(messaging)} messages across 5 channels and 2 donor types")
        print("📁 Saved to: fundraising_messaging.json and messaging_by_channel.json")
        
    except Exception as e:
        print(f"❌ Error generating messaging: {e}")
        import traceback
        traceback.print_exc()