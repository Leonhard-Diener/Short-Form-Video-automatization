import argparse
from pathlib import Path

from topic_picker import pick_series_topic, pick_topic
from narration import write_script

SONGS = ('02 HOME - Resonance', '07 Nujabes - Aruarian Dance', '09 The xx - Intro')


def voiceover(script):
    from models.kokoro import synthesize

    audio = synthesize(script)
    # Keep the voice clean; add the assigned sound in TikTok.
    with (audio.parent / 'tiktok-sounds.tsv').open('a+', encoding='utf-8') as history:
        history.seek(0)
        song = SONGS[sum(1 for _ in history) % len(SONGS)]
        history.write(f'{audio.name}\t{song}\n')
    print(f'TikTok sound: {song}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--script', action='store_true', help='Write a TTS script for the selected topic')
    parser.add_argument('--tts', nargs='?', const='', metavar='SCRIPT',
                        help='Generate an English WAV from a new topic or an existing text file')
    parser.add_argument('--series', help='Start or continue a named series')
    parser.add_argument('--last-topic', default='', help='Previous episode to continue from')
    trends = parser.add_mutually_exclusive_group()
    trends.add_argument('--region', default='DE', type=str.upper, help='Google Trends country code (default: DE)')
    trends.add_argument('--no-trends', action='store_true', help='Skip Google Trends')
    args = parser.parse_args()
    if args.last_topic and not args.series:
        parser.error('--last-topic requires --series')
    region = None if args.no_trends else args.region
    if args.tts and (args.series or args.script):
        parser.error('An existing script cannot be combined with --series or --script')

    def narrate(endpoint, topic, url, sources):
        script = write_script(endpoint, topic, url, sources)
        if args.tts is not None:
            voiceover(script)

    on_pick = narrate if args.script or args.tts is not None else None
    try:
        if args.tts:
            voiceover(Path(args.tts))
            return
        if args.series:
            topic, url = pick_series_topic(args.series, args.last_topic, region=region, on_pick=on_pick)
        else:
            topic, url = pick_topic(input('What should the video be about? '), region=region, on_pick=on_pick)
        print(f'Topic: {topic}')
        print(f'Source: {url}' if url else 'Unverified idea: no matching source found.')
    except (RuntimeError, ValueError, OSError) as error:
        raise SystemExit(str(error))
    except EOFError:
        raise SystemExit('No input received.')
    except KeyboardInterrupt:
        raise SystemExit('Topic search interrupted.')


if __name__ == '__main__':
    main()
