import {expect, test} from '@playwright/test';

test('book reader uses real local semantics, keeps source and remembers imports', async ({page}) => {
  await page.goto('/research');
  await expect(page.getByRole('heading', {name:'Book & memory'})).toBeVisible();
  const source = '# Chapter One\n\nEnergy powers cells. Mountains stand in distant places. Memory preserves earlier events.\n';
  await page.locator('#book-file').setInputFiles({name:'Browser software test.md',mimeType:'text/markdown',buffer:Buffer.from(source)});
  await expect(page.locator('#selected-filename')).toHaveText('Browser software test.md');
  await page.getByRole('button', {name:'Import book',exact:true}).click();
  await expect(page.locator('#book-select')).toContainText('Browser software test');
  await page.getByRole('button', {name:'Open reader',exact:true}).click();
  await expect(page.locator('#source-library')).not.toHaveAttribute('open','');
  await expect(page.locator('#book-reader')).toHaveText(source);
  await expect(page.locator('#book-reader [data-concept-id]').first()).toBeVisible();
  await page.locator('#book-compare').click();
  await expect(page.locator('#book-reader')).toHaveText(source);
  await expect(page.locator('#book-reader [data-concept-id]')).toHaveCount(0);
  await page.reload();
  await expect(page.locator('#book-select')).toContainText('Browser software test');
  await page.getByRole('button', {name:'Fit my retention model'}).click();
  await expect(page.locator('#fit-status')).toContainText('untrained');
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
  const id=await page.locator('#book-select').inputValue();
  expect((await page.request.delete('/v1/research/books/'+id)).status()).toBe(200);
  const clean=await (await page.request.get('/v1/research/state')).json();
  expect(clean.books).toEqual([]);expect(clean.studies).toEqual([]);
});
