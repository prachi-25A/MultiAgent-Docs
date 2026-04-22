import os
from dotenv import load_dotenv
from crewai import Agent, Task, Crew, Process, LLM  # Added LLM here

# Load environment variables
load_dotenv()

# 1. Setup the Groq LLM using CrewAI's native class
# This avoids the Pydantic validation error
my_llm = LLM(
    model="groq/llama-3.3-70b-versatile",
    api_key=os.getenv("GROQ_API_KEY"),
    temperature=0.6
)

# 2. Define Agents
researcher = Agent(
    role='Lead Data Researcher',
    goal='Gather detailed info on {topic}',
    backstory="You are a meticulous researcher with an eye for detail.",
    llm=my_llm,  # Using the new LLM object
    max_rpm=10, 
    verbose=True,
    allow_delegation=False
)

writer = Agent(
    role='Technical Content Writer',
    goal='Write a professional report on {topic}',
    backstory="You specialize in turning raw data into easy-to-read reports.",
    llm=my_llm,
    max_rpm=10,
    verbose=True,
    allow_delegation=False
)

# 3. Define Tasks
research_task = Task(
    description='Search for and summarize the top 3 facts about {topic}.',
    expected_output='A summary of 3 key points.',
    agent=researcher
)

write_task = Task(
    description='Create a short article based on the researcher\'s summary.',
    expected_output='A 300-word article in Markdown.',
    agent=writer
)

# 4. Assemble the Crew
my_crew = Crew(
    agents=[researcher, writer],
    tasks=[research_task, write_task],
    process=Process.sequential
)

# 5. Kickoff
if __name__ == "__main__":
    # This lets you type the topic in the terminal
    target_topic = input("Enter the project topic for the Crew: ")
    
    print(f"### Starting the Crew with topic: {target_topic} ###")
    result = my_crew.kickoff(inputs={'topic': target_topic})
    
    print("\n\n########################")
    print("## FINAL OUTPUT")
    print("########################\n")
    print(result)