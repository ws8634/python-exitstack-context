import logging
import time
import sys
from typing import Any, Callable, Iterator, List, Optional, Set, TypeVar, Generic
from collections.abc import Iterable

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

T = TypeVar('T')


class LargeFileIterator:
    def __init__(self, file_path: str, chunk_size: int = 1024 * 1024, encoding: str = 'utf-8'):
        self.file_path = file_path
        self.chunk_size = chunk_size
        self.encoding = encoding
        self._file = None
        self._position = 0
        self._chunk_count = 0
        self._total_size = 0
        logger.info(f"[LargeFileIterator] 创建大文件迭代器: {file_path}")
        logger.info(f"[LargeFileIterator] 块大小: {chunk_size / 1024:.2f} KB")

    def __enter__(self):
        self._file = open(self.file_path, 'r', encoding=self.encoding)
        self._file.seek(0, 2)
        self._total_size = self._file.tell()
        self._file.seek(0)
        logger.info(f"[LargeFileIterator] 打开文件，总大小: {self._total_size / 1024:.2f} KB")
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self._file:
            self._file.close()
            logger.info(f"[LargeFileIterator] 文件已关闭")
        return False

    def __iter__(self):
        return self

    def __next__(self):
        if not self._file:
            raise RuntimeError("文件未打开，请使用 with 语句")

        chunk = self._file.read(self.chunk_size)
        if not chunk:
            logger.info(f"[LargeFileIterator] 迭代结束，共读取 {self._chunk_count} 个块")
            raise StopIteration

        self._chunk_count += 1
        self._position = self._file.tell()
        progress = (self._position / self._total_size) * 100 if self._total_size > 0 else 100

        if self._chunk_count % 10 == 0 or self._position >= self._total_size:
            logger.info(f"[LargeFileIterator] 读取第 {self._chunk_count} 块，进度: {progress:.2f}%")

        return chunk

    @property
    def progress(self):
        return (self._position / self._total_size) * 100 if self._total_size > 0 else 0


class PaginationIterator(Generic[T]):
    def __init__(self, data: Iterable[T], page_size: int = 10):
        self.data = list(data)
        self.page_size = page_size
        self._current_page = 0
        self._total_pages = (len(self.data) + page_size - 1) // page_size
        logger.info(f"[PaginationIterator] 创建分页迭代器")
        logger.info(f"[PaginationIterator] 总数据量: {len(self.data)}, 每页大小: {page_size}")
        logger.info(f"[PaginationIterator] 总页数: {self._total_pages}")

    def __iter__(self):
        return self

    def __next__(self) -> List[T]:
        if self._current_page >= self._total_pages:
            logger.info(f"[PaginationIterator] 分页迭代结束，共 {self._total_pages} 页")
            raise StopIteration

        start = self._current_page * self.page_size
        end = start + self.page_size
        page_data = self.data[start:end]

        self._current_page += 1
        logger.info(f"[PaginationIterator] 返回第 {self._current_page}/{self._total_pages} 页，共 {len(page_data)} 条记录")

        return page_data

    @property
    def current_page(self):
        return self._current_page

    @property
    def total_pages(self):
        return self._total_pages

    def reset(self):
        self._current_page = 0
        logger.info(f"[PaginationIterator] 分页迭代器已重置")


class FilterDedupIterator(Generic[T]):
    def __init__(self, data: Iterable[T], 
                 filter_func: Optional[Callable[[T], bool]] = None,
                 key_func: Optional[Callable[[T], Any]] = None):
        self.data = iter(data)
        self.filter_func = filter_func
        self.key_func = key_func
        self._seen: Set[Any] = set()
        self._total_count = 0
        self._filtered_count = 0
        self._dedup_count = 0
        logger.info(f"[FilterDedupIterator] 创建过滤去重迭代器")
        logger.info(f"[FilterDedupIterator] 过滤函数: {'已设置' if filter_func else '无'}")
        logger.info(f"[FilterDedupIterator] 去重键函数: {'已设置' if key_func else '无 (使用元素本身)'}")

    def __iter__(self):
        return self

    def __next__(self) -> T:
        while True:
            item = next(self.data)
            self._total_count += 1

            if self.filter_func and not self.filter_func(item):
                self._filtered_count += 1
                if self._filtered_count % 10 == 0:
                    logger.info(f"[FilterDedupIterator] 已过滤 {self._filtered_count} 个元素")
                continue

            key = self.key_func(item) if self.key_func else item
            if key in self._seen:
                self._dedup_count += 1
                if self._dedup_count % 10 == 0:
                    logger.info(f"[FilterDedupIterator] 已去重 {self._dedup_count} 个元素")
                continue

            self._seen.add(key)
            return item

    def get_stats(self):
        stats = {
            'total_processed': self._total_count,
            'filtered': self._filtered_count,
            'deduplicated': self._dedup_count,
            'passed': self._total_count - self._filtered_count - self._dedup_count
        }
        logger.info(f"[FilterDedupIterator] 统计信息: {stats}")
        return stats


class StatefulIterator(Generic[T]):
    def __init__(self, data: Iterable[T], name: str = "StatefulIterator"):
        self.data = list(data)
        self.name = name
        self._index = 0
        self._started = False
        self._paused = False
        self._finished = False
        self._start_time = None
        self._end_time = None
        self._last_access_time = None
        self._access_count = 0
        self._history: List[dict] = []
        logger.info(f"[StatefulIterator] {name} 创建状态迭代器")
        logger.info(f"[StatefulIterator] 数据量: {len(self.data)}")

    def __iter__(self):
        self._started = True
        self._start_time = time.time()
        logger.info(f"[StatefulIterator] {self.name} 开始迭代")
        return self

    def __next__(self) -> T:
        if self._paused:
            raise RuntimeError(f"迭代器 {self.name} 已暂停，请先调用 resume()")

        if self._index >= len(self.data):
            self._finished = True
            self._end_time = time.time()
            logger.info(f"[StatefulIterator] {self.name} 迭代结束")
            self.log_status()
            raise StopIteration

        item = self.data[self._index]
        self._last_access_time = time.time()
        self._access_count += 1

        self._history.append({
            'index': self._index,
            'item': str(item),
            'timestamp': self._last_access_time
        })

        if self._access_count % 10 == 0 or self._index == len(self.data) - 1:
            logger.info(f"[StatefulIterator] {self.name} 当前位置: {self._index + 1}/{len(self.data)}")

        self._index += 1
        return item

    def pause(self):
        if not self._started or self._finished:
            logger.warning(f"[StatefulIterator] {self.name} 无法暂停：未开始或已结束")
            return
        self._paused = True
        logger.info(f"[StatefulIterator] {self.name} 在位置 {self._index} 处暂停")

    def resume(self):
        if not self._paused:
            logger.warning(f"[StatefulIterator] {self.name} 未处于暂停状态")
            return
        self._paused = False
        logger.info(f"[StatefulIterator] {self.name} 从位置 {self._index} 恢复")

    def reset(self):
        self._index = 0
        self._started = False
        self._paused = False
        self._finished = False
        self._start_time = None
        self._end_time = None
        self._history = []
        logger.info(f"[StatefulIterator] {self.name} 已重置")

    def log_status(self):
        status = {
            'name': self.name,
            'started': self._started,
            'paused': self._paused,
            'finished': self._finished,
            'current_index': self._index,
            'total_items': len(self.data),
            'access_count': self._access_count,
            'progress': (self._index / len(self.data)) * 100 if self.data else 100
        }
        if self._start_time and self._end_time:
            status['elapsed_time'] = self._end_time - self._start_time
        logger.info(f"[StatefulIterator] {self.name} 状态: {status}")

    def get_history(self, last_n: Optional[int] = None):
        if last_n:
            return self._history[-last_n:]
        return self._history


class BatchIterator(Generic[T]):
    def __init__(self, data: Iterable[T], batch_size: int = 100):
        self.data = list(data)
        self.batch_size = batch_size
        self._index = 0
        self._batch_count = 0
        logger.info(f"[BatchIterator] 创建批量迭代器，批量大小: {batch_size}")
        logger.info(f"[BatchIterator] 总数据量: {len(self.data)}, 预计批次数: {(len(self.data) + batch_size - 1) // batch_size}")

    def __iter__(self):
        return self

    def __next__(self) -> List[T]:
        if self._index >= len(self.data):
            logger.info(f"[BatchIterator] 批量迭代结束，共 {self._batch_count} 批次")
            raise StopIteration

        end = self._index + self.batch_size
        batch = self.data[self._index:end]
        self._index = end
        self._batch_count += 1

        logger.info(f"[BatchIterator] 产出第 {self._batch_count} 批，大小: {len(batch)}")
        return batch

    def reset(self):
        self._index = 0
        self._batch_count = 0
        logger.info(f"[BatchIterator] 已重置")


class MemoryEfficientIterator:
    def __init__(self, file_path: str, encoding: str = 'utf-8'):
        self.file_path = file_path
        self.encoding = encoding
        self._file = None
        self._line_count = 0
        self._total_lines_estimate = 0
        logger.info(f"[MemoryEfficientIterator] 创建内存高效迭代器: {file_path}")

    def __enter__(self):
        self._file = open(self.file_path, 'r', encoding=self.encoding)
        self._estimate_total_lines()
        logger.info(f"[MemoryEfficientIterator] 打开文件，预计行数: {self._total_lines_estimate}")
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self._file:
            self._file.close()
            logger.info(f"[MemoryEfficientIterator] 文件已关闭，共处理 {self._line_count} 行")
        return False

    def _estimate_total_lines(self):
        import os
        try:
            with open(self.file_path, 'rb') as f:
                buf_size = 1024 * 1024
                read_chars = 0
                lines = 0
                while True:
                    buf = f.read(buf_size)
                    if not buf:
                        break
                    lines += buf.count(b'\n')
                    read_chars += len(buf)
                self._total_lines_estimate = lines
        except:
            self._total_lines_estimate = 0

    def __iter__(self):
        return self

    def __next__(self) -> str:
        if not self._file:
            raise RuntimeError("文件未打开，请使用 with 语句")

        line = self._file.readline()
        if not line:
            logger.info(f"[MemoryEfficientIterator] 迭代结束，共读取 {self._line_count} 行")
            raise StopIteration

        self._line_count += 1
        line = line.rstrip('\n')

        if self._line_count % 1000 == 0:
            progress = (self._line_count / self._total_lines_estimate) * 100 if self._total_lines_estimate > 0 else 0
            logger.info(f"[MemoryEfficientIterator] 已读取 {self._line_count} 行，进度: {progress:.2f}%")

        return line

    @property
    def current_line(self):
        return self._line_count


class CombinedIterator(Generic[T]):
    def __init__(self, *iterators: Iterator[T], name: str = "Combined"):
        self.iterators = list(iterators)
        self.name = name
        self._current_iterator = 0
        self._total_items = 0
        logger.info(f"[CombinedIterator] {name} 创建组合迭代器，共 {len(self.iterators)} 个迭代器")

    def __iter__(self):
        return self

    def __next__(self) -> T:
        while self._current_iterator < len(self.iterators):
            try:
                item = next(self.iterators[self._current_iterator])
                self._total_items += 1
                return item
            except StopIteration:
                logger.info(f"[CombinedIterator] {self.name} 迭代器 {self._current_iterator + 1} 耗尽")
                self._current_iterator += 1

        logger.info(f"[CombinedIterator] {self.name} 所有迭代器耗尽，共产出 {self._total_items} 个元素")
        raise StopIteration

    def reset(self):
        for i in range(len(self.iterators)):
            if hasattr(self.iterators[i], 'reset'):
                self.iterators[i].reset()
        self._current_iterator = 0
        self._total_items = 0
        logger.info(f"[CombinedIterator] {self.name} 已重置")
