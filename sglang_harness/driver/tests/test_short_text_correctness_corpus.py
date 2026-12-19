import json
import os
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def text_parts(messages):
    result = []
    for message in messages:
        content = message.get('content')
        if isinstance(content, str):
            result.append(content)
        elif isinstance(content, list):
            result.extend(part['text'] for part in content
                          if isinstance(part, dict) and isinstance(part.get('text'), str))
    return result


class ShortTextCorpusTests(unittest.TestCase):
    def test_derivative_keeps_source_text_and_only_removes_images(self):
        fixture_root = Path(os.environ.get('SGLANG_REPLAY_FIXTURE_ROOT', ROOT / 'inputs'))
        source_path = fixture_root / 'replay_corpus_common_100k.jsonl'
        corpus_path = fixture_root / 'correctness_short_text_media_stripped.jsonl'
        manifest_path = fixture_root / 'correctness_short_text_media_stripped_manifest.json'
        if not all(path.is_file() for path in (source_path, corpus_path, manifest_path)):
            self.skipTest('replay corpus fixtures are optional; set SGLANG_REPLAY_FIXTURE_ROOT to their directory')
        source_rows = [json.loads(line) for line in source_path.read_text().splitlines() if line]
        corpus = [json.loads(line) for line in corpus_path.read_text().splitlines() if line]
        manifest = json.loads(manifest_path.read_text())
        self.assertEqual(len(corpus), 27)
        self.assertEqual(len(manifest['rows']), 27)
        self.assertEqual(sum(row['role'] == 'scored' for row in manifest['rows']), 3)

        for row, record in zip(corpus, manifest['rows']):
            source = source_rows[record['source_row_1based'] - 1]
            source_messages = source.get('final_request_messages') or source.get('messages')
            transformed_messages = row.get('final_request_messages') or row.get('messages')
            self.assertEqual(row['task_id'], record['transformed_task_id'])
            self.assertEqual(text_parts(transformed_messages), text_parts(source_messages))
            self.assertFalse(any(isinstance(part, dict) and part.get('type') == 'image_url'
                                 for message in transformed_messages
                                 for part in (message.get('content') if isinstance(message.get('content'), list) else [])))
            self.assertTrue(any(isinstance(part, dict) and part.get('type') == 'image_url'
                                for message in source_messages
                                for part in (message.get('content') if isinstance(message.get('content'), list) else [])))


if __name__ == '__main__':
    unittest.main()
