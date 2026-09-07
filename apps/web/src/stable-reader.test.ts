// @vitest-environment jsdom
import {it, expect} from 'vitest';
import {renderStable} from './stable-reader';
import {sha256Text} from './renderer';

it('preserves exact Unicode and refuses corrupted source before styling', async () => {
  const source = 'Energy 👩🏽‍💻 & <b>not markup</b>.';
  const reader = document.createElement('div');
  const response = {source_sha256: await sha256Text(source), policy_version: 'stable-semantic-families-1', features:[1,0,0,0,0,0,0,0], words:[{start:0,end:6,text:'Energy',concept_id:'1'.repeat(24),family:'matter',active:true,similarity:.4}]};
  await renderStable(reader, source, response);
  expect(reader.textContent).toBe(source);
  expect(reader.querySelector('b')).toBeNull();
  expect(reader.querySelector('[data-family=matter]')).not.toBeNull();
  await expect(renderStable(reader, source+'x', response)).rejects.toThrow();
});
