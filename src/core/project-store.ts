import type { Mesh } from './mesh';

export interface SavedProject {
  version: 1;
  name: string;
  fragments: { id: string; name: string; mesh: Mesh }[];
  activeId: string | null;
  draft: Mesh | null;
}

/** Local browser storage; transactions serialize complete project snapshots. */
export class ProjectStore {
  private database: Promise<IDBDatabase>;
  private queue: Promise<void> = Promise.resolve();
  constructor(factory: IDBFactory = indexedDB, name = 'senseforge-project-v1') {
    this.database = new Promise((resolve, reject) => {
      const req = factory.open(name, 1);
      req.onupgradeneeded = () => req.result.createObjectStore('project');
      req.onerror = () => reject(req.error ?? new Error('Не удалось открыть хранилище'));
      req.onblocked = () => reject(new Error('Хранилище заблокировано другой вкладкой'));
      req.onsuccess = () => { req.result.onversionchange = () => req.result.close(); resolve(req.result); };
    });
  }
  async load(): Promise<SavedProject | null> {
    const db = await this.database;
    return new Promise((resolve, reject) => {
      const tx = db.transaction('project', 'readonly');
      const req = tx.objectStore('project').get('current');
      req.onsuccess = () => resolve(req.result ?? null);
      req.onerror = () => reject(req.error);
    });
  }
  save(project: SavedProject): Promise<void> {
    // Freeze the snapshot at submission time; later edits must not change queued writes.
    const snapshot = structuredClone(project);
    const write = this.queue.catch(() => {}).then(async () => {
      const db = await this.database;
      return new Promise<void>((resolve, reject) => {
        const tx = db.transaction('project', 'readwrite');
        tx.objectStore('project').put(snapshot, 'current');
        tx.oncomplete = () => resolve();
        tx.onerror = () => reject(tx.error ?? new Error('Ошибка записи проекта'));
        tx.onabort = () => reject(tx.error ?? new Error('Сохранение проекта прервано'));
      });
    });
    this.queue = write;
    return write;
  }
}
