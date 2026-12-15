import argparse
import subprocess
from pathlib import Path

from topic_picker import pick_series_topic
from topic_picker.picker import route_subject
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
    parser.add_argument('subject', nargs='?', help='Video topic; asks interactively if omitted')
    parser.add_argument('--topic-only', action='store_true', help='Only research a topic')
    parser.add_argument('--script', action='store_true', help='Write a TTS script for the selected topic')
    parser.add_argument('--tts', nargs='?', const='', metavar='SCRIPT',
                        help='Generate an English WAV from a new topic or an existing text file')
    parser.add_argument('--series', help='Start or continue a named series')
    parser.add_argument('--last-topic', default='', help='Previous episode to continue from')
    trends = parser.add_mutually_exclusive_group()
    trends.add_argument('--region', type=str.upper, help='Opt into regional Google Trends for open-ended topics')
    trends.add_argument('--no-trends', action='store_true', help='Skip Google Trends')
    args = parser.parse_args()
    if args.last_topic and not args.series:
        parser.error('--last-topic requires --series')
    if args.subject and (args.series or args.tts):
        parser.error('Use a subject, a series or an existing script, not several at once')
    if args.topic_only and (args.script or args.tts is not None):
        parser.error('--topic-only cannot be combined with --script or --tts')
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
        subject = args.series or args.subject or input('What should the video be about? ')
        if not args.topic_only and not on_pick:
            from video import create_video
            output = create_video(subject, region, args.series, args.last_topic)
            print(f'Fertiges Video: {output}')
            return
        if args.series:
            topic, url = pick_series_topic(args.series, args.last_topic, region=region, on_pick=on_pick)
        else:
            topic, url = route_subject(subject, region, on_pick)
        print(f'Topic: {topic}')
        print(f'Source: {url}' if url else 'Unverified idea: no matching source found.')
    except (RuntimeError, ValueError, OSError, subprocess.CalledProcessError) as error:
        raise SystemExit(str(error))
    except EOFError:
        raise SystemExit('No input received.')
    except KeyboardInterrupt:
        raise SystemExit('Topic search interrupted.')


if __name__ == '__main__':
    main()
