import { describe, expect, it } from 'vitest';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';

describe('Windows installer encoding', () => {
  it('starts with UTF-8 BOM for Windows PowerShell 5.1', () => {
    const script = readFileSync(resolve(process.cwd(), 'install-windows.ps1'));
    expect([...script.subarray(0, 3)]).toEqual([0xef, 0xbb, 0xbf]);
    expect(script.toString('utf8')).toContain('Нужна 64-битная Windows');
  });
  it('keeps repair script compatible with Windows PowerShell 5.1', () => {
    const script = readFileSync(resolve(process.cwd(), 'repair-windows.ps1'));
    expect([...script.subarray(0, 3)]).toEqual([0xef, 0xbb, 0xbf]);
    expect(script.toString('utf8')).toContain('pyrealsense2==2.50.0.3812');
  });
});
