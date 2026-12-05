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
    expect(script.toString('utf8')).toContain('npm.cmd run build');
    expect(script.toString('utf8')).toContain('sys.maxsize');
  });
  it('ships an optional desktop installer and explicit Electron download', () => {
    const ps = readFileSync(resolve(process.cwd(), 'install-desktop.ps1'));
    expect([...ps.subarray(0, 3)]).toEqual([0xef, 0xbb, 0xbf]);
    expect(ps.toString('utf8')).toContain('electron\\install.js');
    expect(readFileSync(resolve(process.cwd(), 'repair-windows.ps1'), 'utf8')).toContain("'install-desktop.ps1'");
    const shell = readFileSync(resolve(process.cwd(), 'desktop/main.cjs'), 'utf8');
    expect(shell).toContain('nodeIntegration: false'); expect(shell).toContain('contextIsolation: true');
  });

});
