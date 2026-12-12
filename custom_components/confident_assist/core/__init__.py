"""The provider-neutral logic of the agent.

Nothing here knows which decision API or fallback is in use. It reads the house,
asks typed questions, and turns the answers into a Home Assistant intent.
"""
