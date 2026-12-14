# TikTok Video Generator

The idea is to turn tech news, odd facts and everyday questions into short videos with a voiceover and simple drawings. Im using the german Tiktoker *70 Sekunden Wiki* as my inspiration.

## How it works, step by step

1. **Pick a category.** Choose from a list like tech, fun facts or country stereotypes, or continue a series like *How AI Works*.
2. **Find a few ideas.** Qwen looks for trending stories or picks a country at random and sums up each video idea in one sentence. For a series, it takes the next importnt question.
3. **Check recent uploads.** Skip topics that already got covered.
4. **Research the best idea.** Qwen searches in the local language too. It saves the important content, link and fact.
5. **Write the script.** Qwen turns the facts into narration which contains comparisons and jokes.
6. **Create the voiceover.** A text-to-speech model reads the script in a humanlike voice.
7. **Plan the drawings.** Qwen breaks the narration into scenes and describes each illustration for FLUX.2 Klein 4B to draw locally.
8. **Put the video together.** Qwen uses a video editor to time the drawings to the voiceover, then exports the finished video.

## Why FLUX draws the scenes

The SVG experiment (`qwen_svg_experiment.py`) fails even on a simple smiley: Qwen often places the eyes and mouth outside the face. The first test of the new approach is `python generate_smiley.py`, which asks FLUX to draw the same subject and saves it as `smiley.png`.

## What does an episode look like?

- **German Stereotypes?** A tourist visits a different country each week. He lands in Hamburg wearing Lederhosen, learns to tell Bavarian and Swabian pretzels apart, and flies home with a suitcase full of bread.
- **What’s the most common street name in Germany?** Is it *Hauptstraße* or *Bahnhofstraße*? How did those streets get their names in the first place? And if you follow a *Bahnhofstraße* today, what are the odds you’ll actually find a train station?
- **Does time pass faster or slower in space?** Compare three clocks: one on Earth, one on the space station and one on a GPS satellite. The two in orbit drift in opposite directions.

## How Qwen finds a story

Run `.venv\Scripts\python main.py` and enter a subject. Qwen checks [Google Trends](https://trends.google.com/trending) for Germany first. If a trending search fits, it inspires one of the three questions. The others work any day. Use `--region US` to switch countries or `--no-trends` to skip this step.

Qwen browses these feeds for a question worth asking or a comparison that catches it by surprise.

- **Tech:** Qwen browses [Explain that Stuff](https://www.explainthatstuff.com/) for familiar gadgets that do something unexpected. Can a speaker aim sound at just one person? What happens if they take a step to the left?
- **Country trivia:** [Atlas Obscura](https://www.atlasobscura.com/) and German Wikipedia’s [Schon gewusst?](https://de.wikipedia.org/wiki/Wikipedia:Hauptseite) turn up local oddities and little-known traditions.
- **Maps:** Qwen browses [r/MapPorn](https://www.reddit.com/r/MapPorn/top/?t=month) for patterns like a street name that’s everywhere on one side of a border and rare on the other.
- **Comparisons:** Qwen flips through [Our World in Data’s Data Insights](https://ourworldindata.org/data-insights) for charts where one country stands out from its neighbors.
- **Science:** Qwen reads popular questions on [r/askscience](https://www.reddit.com/r/askscience/top/?t=month) and [Physics Stack Exchange](https://physics.stackexchange.com/questions?sort=votes) to see what suprises people.

Qwen3.5-4B runs locally through llama.cpp and writes a search query. [DDGS](https://pypi.org/project/ddgs/) sends it to public search engines for free. Qwen turns the snippets into video ideas, then the picker chooses one at random and shows its source.

Before writing the script, Qwen checks the facts, saves the links and skips topics covered in recent videos. Then it pairs each joke or explanation with a drawing and times it to the voiceover.
