import logging
import time
import sys
import asyncio
import json
import os
import threading
from typing import Any, Callable, Iterator, List, Optional, Set, TypeVar, Generic, Union, Dict
from collections.abc import Iterable
from dataclasses import dataclass, field, asdict
from abc import ABC, abstractmethod
from datetime import datetime

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

T = TypeVar('T')


@dataclass
class IteratorState:
    name: str = "Iterator"
    current_index: int = 0
    total_items: int = 0
    start_time: Optional[float] = None
    end_time: Optional[float] = None
    items_processed: int = 0
    last_item: Optional[str] = None
    error_count: int = 0
    last_error: Optional[str] = None
    paused: bool = False
    finished: bool = False
    checkpoints: List[Dict[str, Any]] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def elapsed(self) -> float:
        if self.start_time is None:
            return 0.0
        if self.end_time is None:
            return time.perf_counter() - self.start_time
        return self.end_time - self.start_time

    @property
    def progress(self) -> float:
        if self.total_items == 0:
            return 0.0
        return (self.items_processed / self.total_items) * 100

    def to_dict(self) -> Dict[str, Any]:
        return {
            'name': self.name,
            'current_index': self.current_index,
            'total_items': self.total_items,
            'start_time': self.start_time,
            'end_time': self.end_time,
            'items_processed': self.items_processed,
            'last_item': self.last_item,
            'error_count': self.error_count,
            'last_error': self.last_error,
            'paused': self.paused,
            'finished': self.finished,
            'progress': self.progress,
            'elapsed': self.elapsed,
            'checkpoints': self.checkpoints,
            'metadata': self.metadata
        }

    def save(self, file_path: str) -> None:
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)
        logger.info(f"[IteratorState] 状态已保存到: {file_path}")

    @classmethod
    def load(cls, file_path: str) -> 'IteratorState':
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        state = cls()
        state.name = data.get('name', 'Iterator')
        state.current_index = data.get('current_index', 0)
        state.total_items = data.get('total_items', 0)
        state.start_time = data.get('start_time')
        state.end_time = data.get('end_time')
        state.items_processed = data.get('items_processed', 0)
        state.last_item = data.get('last_item')
        state.error_count = data.get('error_count', 0)
        state.last_error = data.get('last_error')
        state.paused = data.get('paused', False)
        state.finished = data.get('finished', False)
        state.checkpoints = data.get('checkpoints', [])
        state.metadata = data.get('metadata', {})
        logger.info(f"[IteratorState] 状态已从文件恢复: {file_path}")
        return state


class BaseIterator(Generic[T], ABC):
    def __init__(self, name: str = "BaseIterator"):
        self.name = name
        self.state = IteratorState(name=name)
        self._lock = threading.RLock()
        logger.info(f"[{self.__class__.__name__}] 创建迭代器: {name}")

    @abstractmethod
    def _get_next(self) -> T:
        pass

    def __iter__(self) -> 'BaseIterator[T]':
        with self._lock:
            self.state.start_time = time.perf_counter()
            self.state.paused = False
            self.state.finished = False
            logger.info(f"[{self.__class__.__name__}] {self.name} 开始迭代")
            return self

    def __next__(self) -> T:
        with self._lock:
            if self.state.finished:
                raise StopIteration
            if self.state.paused:
                raise RuntimeError(f"迭代器 {self.name} 已暂停，请先恢复")

            try:
                item = self._get_next()
                self.state.items_processed += 1
                self.state.current_index += 1
                self.state.last_item = str(item) if item is not None else None

                if self.state.items_processed % 10 == 0:
                    logger.info(f"[{self.__class__.__name__}] {self.name} 进度: {self.state.progress:.2f}% ({self.state.items_processed}/{self.state.total_items})")

                return item
            except StopIteration:
                self.state.finished = True
                self.state.end_time = time.perf_counter()
                logger.info(f"[{self.__class__.__name__}] {self.name} 迭代完成，共处理 {self.state.items_processed} 项")
                raise
            except Exception as e:
                self.state.error_count += 1
                self.state.last_error = str(e)
                logger.error(f"[{self.__class__.__name__}] {self.name} 迭代错误: {e}")
                raise

    def pause(self) -> None:
        with self._lock:
            if self.state.finished:
                logger.warning(f"[{self.__class__.__name__}] {self.name} 已完成，无法暂停")
                return
            self.state.paused = True
            logger.info(f"[{self.__class__.__name__}] {self.name} 在位置 {self.state.current_index} 处暂停")

    def resume(self) -> None:
        with self._lock:
            if not self.state.paused:
                logger.warning(f"[{self.__class__.__name__}] {self.name} 未处于暂停状态")
                return
            self.state.paused = False
            logger.info(f"[{self.__class__.__name__}] {self.name} 从位置 {self.state.current_index} 恢复")

    def checkpoint(self, metadata: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        with self._lock:
            checkpoint = {
                'index': self.state.current_index,
                'items_processed': self.state.items_processed,
                'timestamp': time.perf_counter(),
                'datetime': datetime.now().isoformat(),
                'metadata': metadata or {}
            }
            self.state.checkpoints.append(checkpoint)
            logger.info(f"[{self.__class__.__name__}] {self.name} 创建检查点 #{len(self.state.checkpoints)}")
            return checkpoint

    def get_state(self) -> IteratorState:
        with self._lock:
            return self.state

    def log_status(self) -> None:
        with self._lock:
            status = {
                'name': self.name,
                'current_index': self.state.current_index,
                'total_items': self.state.total_items,
                'items_processed': self.state.items_processed,
                'progress': f"{self.state.progress:.2f}%",
                'paused': self.state.paused,
                'finished': self.state.finished,
                'error_count': self.state.error_count,
                'checkpoints': len(self.state.checkpoints)
            }
            if self.state.start_time:
                status['elapsed'] = f"{self.state.elapsed:.3f}s"
            logger.info(f"[{self.__class__.__name__}] {self.name} 状态: {status}")


class LargeFileIterator(BaseIterator[str]):
    def __init__(self, file_path: str, chunk_size: int = 1024 * 1024, encoding: str = 'utf-8'):
        super().__init__(f"LargeFile:{os.path.basename(file_path)}")
        self.file_path = file_path
        self.chunk_size = chunk_size
        self.encoding = encoding
        self._file = None
        self._position = 0
        self._total_size = 0
        logger.info(f"[LargeFileIterator] 文件: {file_path}, 块大小: {chunk_size / 1024:.2f} KB")

    def __enter__(self) -> 'LargeFileIterator':
        self._file = open(self.file_path, 'r', encoding=self.encoding)
        self._file.seek(0, 2)
        self._total_size = self._file.tell()
        self._file.seek(0)
        self.state.total_items = (self._total_size + self.chunk_size - 1) // self.chunk_size
        logger.info(f"[LargeFileIterator] 打开文件，总大小: {self._total_size / 1024:.2f} KB")
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        if self._file:
            self._file.close()
            logger.info(f"[LargeFileIterator] 文件已关闭，共读取 {self.state.items_processed} 个块")
        return False

    def _get_next(self) -> str:
        if not self._file:
            raise RuntimeError("文件未打开，请使用 with 语句")

        chunk = self._file.read(self.chunk_size)
        if not chunk:
            raise StopIteration

        self._position = self._file.tell()
        return chunk

    @property
    def progress(self) -> float:
        if self._total_size == 0:
            return 0.0
        return (self._position / self._total_size) * 100


class PaginationIterator(BaseIterator[List[T]]):
    def __init__(self, data: Iterable[T], page_size: int = 10):
        self.data = list(data)
        self.page_size = page_size
        super().__init__("PaginationIterator")
        self.state.total_items = (len(self.data) + page_size - 1) // page_size
        logger.info(f"[PaginationIterator] 总数据量: {len(self.data)}, 每页大小: {page_size}, 总页数: {self.state.total_items}")

    def _get_next(self) -> List[T]:
        if self.state.current_index >= self.state.total_items:
            raise StopIteration

        start = self.state.current_index * self.page_size
        end = start + self.page_size
        page_data = self.data[start:end]

        logger.info(f"[PaginationIterator] 返回第 {self.state.current_index + 1}/{self.state.total_items} 页，共 {len(page_data)} 条记录")
        return page_data

    def reset(self) -> None:
        self.state.current_index = 0
        self.state.items_processed = 0
        self.state.paused = False
        self.state.finished = False
        logger.info(f"[PaginationIterator] 分页迭代器已重置")

    @property
    def current_page(self) -> int:
        return self.state.current_index + 1

    @property
    def total_pages(self) -> int:
        return self.state.total_items


class FilterDedupIterator(BaseIterator[T]):
    def __init__(self, data: Iterable[T],
                 filter_func: Optional[Callable[[T], bool]] = None,
                 key_func: Optional[Callable[[T], Any]] = None):
        self._data_iter = iter(data)
        self.filter_func = filter_func
        self.key_func = key_func
        self._seen: Set[Any] = set()
        self._filtered_count = 0
        self._dedup_count = 0
        super().__init__("FilterDedupIterator")
        logger.info(f"[FilterDedupIterator] 过滤函数: {'已设置' if filter_func else '无'}")
        logger.info(f"[FilterDedupIterator] 去重键函数: {'已设置' if key_func else '无'}")

    def _get_next(self) -> T:
        while True:
            item = next(self._data_iter)

            if self.filter_func and not self.filter_func(item):
                self._filtered_count += 1
                continue

            key = self.key_func(item) if self.key_func else item
            if key in self._seen:
                self._dedup_count += 1
                continue

            self._seen.add(key)
            return item

    def get_stats(self) -> Dict[str, Any]:
        stats = {
            'items_processed': self.state.items_processed,
            'filtered': self._filtered_count,
            'deduplicated': self._dedup_count,
            'unique_items': len(self._seen)
        }
        logger.info(f"[FilterDedupIterator] 统计信息: {stats}")
        return stats


class StatefulIterator(BaseIterator[T]):
    def __init__(self, data: Iterable[T], name: str = "StatefulIterator"):
        self.data = list(data)
        super().__init__(name)
        self.state.total_items = len(self.data)
        self._history: List[Dict[str, Any]] = []
        logger.info(f"[StatefulIterator] 数据量: {len(self.data)}")

    def _get_next(self) -> T:
        if self.state.current_index >= len(self.data):
            raise StopIteration

        item = self.data[self.state.current_index]

        self._history.append({
            'index': self.state.current_index,
            'item': str(item),
            'timestamp': time.perf_counter()
        })

        return item

    def get_history(self, last_n: Optional[int] = None) -> List[Dict[str, Any]]:
        if last_n:
            return self._history[-last_n:]
        return self._history.copy()

    def set_start_position(self, index: int) -> None:
        if 0 <= index <= len(self.data):
            self.state.current_index = index
            logger.info(f"[StatefulIterator] 设置起始位置: {index}")
        else:
            raise ValueError(f"起始位置 {index} 超出范围 [0, {len(self.data)}]")


class BatchIterator(BaseIterator[List[T]]):
    def __init__(self, data: Iterable[T], batch_size: int = 100):
        self.data = list(data)
        self.batch_size = batch_size
        super().__init__("BatchIterator")
        self.state.total_items = (len(self.data) + batch_size - 1) // batch_size
        logger.info(f"[BatchIterator] 总数据量: {len(self.data)}, 批量大小: {batch_size}, 预计批次数: {self.state.total_items}")

    def _get_next(self) -> List[T]:
        if self.state.current_index >= self.state.total_items:
            raise StopIteration

        start = self.state.current_index * self.batch_size
        end = start + self.batch_size
        batch = self.data[start:end]

        logger.info(f"[BatchIterator] 产出第 {self.state.current_index + 1} 批，大小: {len(batch)}")
        return batch

    def reset(self) -> None:
        self.state.current_index = 0
        self.state.items_processed = 0
        self.state.paused = False
        self.state.finished = False
        logger.info(f"[BatchIterator] 已重置")


class MemoryEfficientIterator(BaseIterator[str]):
    def __init__(self, file_path: str, encoding: str = 'utf-8', start_line: int = 0):
        super().__init__(f"MemoryEfficient:{os.path.basename(file_path)}")
        self.file_path = file_path
        self.encoding = encoding
        self._file = None
        self._start_line = start_line
        self._total_lines_estimate = 0
        logger.info(f"[MemoryEfficientIterator] 文件: {file_path}, 起始行: {start_line}")

    def __enter__(self) -> 'MemoryEfficientIterator':
        self._file = open(self.file_path, 'r', encoding=self.encoding)
        self._estimate_total_lines()

        if self._start_line > 0:
            skipped = 0
            while skipped < self._start_line:
                line = self._file.readline()
                if not line:
                    break
                skipped += 1
            self.state.current_index = self._start_line
            self.state.items_processed = self._start_line
            logger.info(f"[MemoryEfficientIterator] 跳过前 {skipped} 行，从第 {self._start_line + 1} 行开始")

        logger.info(f"[MemoryEfficientIterator] 打开文件，预计行数: {self._total_lines_estimate}")
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        if self._file:
            self._file.close()
            logger.info(f"[MemoryEfficientIterator] 文件已关闭，共处理 {self.state.items_processed} 行")
        return False

    def _estimate_total_lines(self) -> None:
        try:
            with open(self.file_path, 'rb') as f:
                buf_size = 1024 * 1024
                lines = 0
                while True:
                    buf = f.read(buf_size)
                    if not buf:
                        break
                    lines += buf.count(b'\n')
                self._total_lines_estimate = lines
                self.state.total_items = max(lines, 1)
        except Exception as e:
            logger.warning(f"[MemoryEfficientIterator] 估算行数失败: {e}")
            self._total_lines_estimate = 0
            self.state.total_items = 0

    def _get_next(self) -> str:
        if not self._file:
            raise RuntimeError("文件未打开，请使用 with 语句")

        line = self._file.readline()
        if not line:
            raise StopIteration

        line = line.rstrip('\n')

        if self.state.items_processed % 1000 == 0 and self.state.items_processed > 0:
            progress = (self.state.items_processed / self._total_lines_estimate) * 100 if self._total_lines_estimate > 0 else 0
            logger.info(f"[MemoryEfficientIterator] 已读取 {self.state.items_processed} 行，进度: {progress:.2f}%")

        return line

    @property
    def current_line(self) -> int:
        return self.state.current_index


class CombinedIterator(BaseIterator[T]):
    def __init__(self, *iterators: Iterator[T], name: str = "Combined"):
        self._iterators = list(iterators)
        self._current_iterator_idx = 0
        super().__init__(name)
        logger.info(f"[CombinedIterator] 创建组合迭代器，共 {len(self._iterators)} 个迭代器")

    def _get_next(self) -> T:
        while self._current_iterator_idx < len(self._iterators):
            try:
                item = next(self._iterators[self._current_iterator_idx])
                return item
            except StopIteration:
                logger.info(f"[CombinedIterator] {self.name} 迭代器 {self._current_iterator_idx + 1} 耗尽")
                self._current_iterator_idx += 1

        logger.info(f"[CombinedIterator] {self.name} 所有迭代器耗尽，共产出 {self.state.items_processed} 个元素")
        raise StopIteration

    def reset(self) -> None:
        for i in range(len(self._iterators)):
            if hasattr(self._iterators[i], 'reset'):
                self._iterators[i].reset()
        self._current_iterator_idx = 0
        self.state.current_index = 0
        self.state.items_processed = 0
        self.state.paused = False
        self.state.finished = False
        logger.info(f"[CombinedIterator] {self.name} 已重置")


class CheckpointIterator(BaseIterator[T]):
    def __init__(self, data: Iterable[T],
                 checkpoint_interval: int = 100,
                 state_file: Optional[str] = None,
                 name: str = "CheckpointIterator"):
        self._data = list(data)
        self.checkpoint_interval = checkpoint_interval
        self.state_file = state_file
        self._last_checkpoint_items = 0
        super().__init__(name)
        self.state.total_items = len(self._data)

        if state_file and os.path.exists(state_file):
            self._restore_from_checkpoint()

        logger.info(f"[CheckpointIterator] 总数据量: {len(self._data)}, 检查点间隔: {checkpoint_interval}")

    def _restore_from_checkpoint(self) -> None:
        if not self.state_file or not os.path.exists(self.state_file):
            return

        try:
            saved_state = IteratorState.load(self.state_file)
            if saved_state.finished:
                logger.info(f"[CheckpointIterator] 状态文件显示已完成，从开头开始")
                return

            self.state.current_index = saved_state.current_index
            self.state.items_processed = saved_state.items_processed
            self._last_checkpoint_items = saved_state.items_processed
            logger.info(f"[CheckpointIterator] 从检查点恢复，当前位置: {self.state.current_index}")
        except Exception as e:
            logger.warning(f"[CheckpointIterator] 恢复检查点失败: {e}，从开头开始")

    def _get_next(self) -> T:
        if self.state.current_index >= len(self._data):
            self._save_final_checkpoint()
            raise StopIteration

        item = self._data[self.state.current_index]

        if self.state.items_processed > 0 and \
           (self.state.items_processed - self._last_checkpoint_items) >= self.checkpoint_interval:
            self._save_checkpoint()

        return item

    def _save_checkpoint(self) -> None:
        self.checkpoint()
        self._last_checkpoint_items = self.state.items_processed

        if self.state_file:
            self.state.save(self.state_file)
            logger.info(f"[CheckpointIterator] 检查点已保存到: {self.state_file}")

    def _save_final_checkpoint(self) -> None:
        self.state.finished = True
        self.state.end_time = time.perf_counter()
        if self.state_file:
            self.state.save(self.state_file)
            logger.info(f"[CheckpointIterator] 最终状态已保存到: {self.state_file}")

    def force_checkpoint(self) -> None:
        self._save_checkpoint()
        logger.info(f"[CheckpointIterator] 强制创建检查点，位置: {self.state.current_index}")

    def save_checkpoint(self) -> None:
        self._save_checkpoint()
        logger.info(f"[CheckpointIterator] 保存检查点，位置: {self.state.current_index}")

    def set_start_position(self, index: int) -> None:
        if 0 <= index <= len(self._data):
            self.state.current_index = index
            self.state.items_processed = index
            logger.info(f"[CheckpointIterator] 设置起始位置: {index}")
        else:
            raise ValueError(f"起始位置 {index} 超出范围 [0, {len(self._data)}]")

    def set_position(self, index: int) -> None:
        self.set_start_position(index)


class PersistentIteratorWrapper(Generic[T]):
    def __init__(self,
                 iterator: Iterator[T],
                 state_file: str,
                 name: str = "PersistentIterator",
                 auto_save_interval: int = 50):
        self._iterator = iterator
        self.state_file = state_file
        self.name = name
        self.auto_save_interval = auto_save_interval
        self._lock = threading.RLock()
        self.state = self._load_or_init_state()
        logger.info(f"[PersistentIteratorWrapper] 创建持久化迭代器包装器: {name}, 状态文件: {state_file}, 自动保存间隔: {auto_save_interval}")

    def _load_or_init_state(self) -> IteratorState:
        if os.path.exists(self.state_file):
            try:
                state = IteratorState.load(self.state_file)
                if state.finished:
                    logger.info(f"[PersistentIteratorWrapper] 状态文件显示已完成，创建新状态")
                    return IteratorState(name=self.name)
                return state
            except Exception as e:
                logger.warning(f"[PersistentIteratorWrapper] 加载状态失败: {e}，创建新状态")

        return IteratorState(name=self.name)

    def __iter__(self) -> 'PersistentIteratorWrapper[T]':
        with self._lock:
            self.state.start_time = time.perf_counter()
            logger.info(f"[PersistentIteratorWrapper] {self.name} 开始迭代")
            return self

    def __next__(self) -> T:
        with self._lock:
            try:
                item = next(self._iterator)
                self.state.items_processed += 1
                self.state.current_index += 1
                self.state.last_item = str(item) if item is not None else None

                if self.state.items_processed % self.auto_save_interval == 0:
                    self._save_state()

                return item
            except StopIteration:
                self.state.finished = True
                self.state.end_time = time.perf_counter()
                self._save_state()
                logger.info(f"[PersistentIteratorWrapper] {self.name} 迭代完成，共处理 {self.state.items_processed} 项")
                raise
            except Exception as e:
                self.state.error_count += 1
                self.state.last_error = str(e)
                self._save_state()
                logger.error(f"[PersistentIteratorWrapper] {self.name} 迭代错误: {e}")
                raise

    def _save_state(self) -> None:
        try:
            self.state.save(self.state_file)
        except Exception as e:
            logger.warning(f"[PersistentIteratorWrapper] 保存状态失败: {e}")

    def get_state(self) -> IteratorState:
        with self._lock:
            return self.state

    def log_status(self) -> None:
        with self._lock:
            logger.info(f"[PersistentIteratorWrapper] {self.name} 状态:")
            logger.info(f"  位置: {self.state.current_index}")
            logger.info(f"  已处理: {self.state.items_processed}")
            logger.info(f"  进度: {self.state.progress:.2f}%")
            logger.info(f"  已暂停: {self.state.paused}")
            logger.info(f"  已完成: {self.state.finished}")
            logger.info(f"  错误数: {self.state.error_count}")


class AsyncBaseIterator(Generic[T], ABC):
    def __init__(self, name: str = "AsyncBaseIterator"):
        self.name = name
        self.state = IteratorState(name=name)
        self._lock = asyncio.Lock()
        logger.info(f"[{self.__class__.__name__}] 创建异步迭代器: {name}")

    @abstractmethod
    async def _get_next(self) -> T:
        pass

    def __aiter__(self) -> 'AsyncBaseIterator[T]':
        return self

    async def __anext__(self) -> T:
        async with self._lock:
            if self.state.finished:
                raise StopAsyncIteration
            if self.state.paused:
                raise RuntimeError(f"异步迭代器 {self.name} 已暂停")

            try:
                item = await self._get_next()
                self.state.items_processed += 1
                self.state.current_index += 1
                self.state.last_item = str(item) if item is not None else None

                if self.state.items_processed % 10 == 0:
                    logger.info(f"[{self.__class__.__name__}] {self.name} 进度: {self.state.progress:.2f}%")

                return item
            except StopAsyncIteration:
                self.state.finished = True
                self.state.end_time = time.perf_counter()
                logger.info(f"[{self.__class__.__name__}] {self.name} 异步迭代完成")
                raise
            except Exception as e:
                self.state.error_count += 1
                self.state.last_error = str(e)
                logger.error(f"[{self.__class__.__name__}] {self.name} 异步迭代错误: {e}")
                raise


class AsyncFileIterator(AsyncBaseIterator[str]):
    def __init__(self, file_path: str, encoding: str = 'utf-8', chunk_size: int = 1024):
        super().__init__(f"AsyncFile:{os.path.basename(file_path)}")
        self.file_path = file_path
        self.encoding = encoding
        self.chunk_size = chunk_size
        self._file = None
        self._total_size = 0
        logger.info(f"[AsyncFileIterator] 文件: {file_path}, 块大小: {chunk_size}")

    async def __aenter__(self) -> 'AsyncFileIterator':
        self._file = open(self.file_path, 'r', encoding=self.encoding)
        self._file.seek(0, 2)
        self._total_size = self._file.tell()
        self._file.seek(0)
        self.state.total_items = (self._total_size + self.chunk_size - 1) // self.chunk_size
        self.state.start_time = time.perf_counter()
        logger.info(f"[AsyncFileIterator] 异步打开文件，总大小: {self._total_size} 字节")
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> bool:
        if self._file:
            self._file.close()
            self.state.end_time = time.perf_counter()
            logger.info(f"[AsyncFileIterator] 异步文件已关闭，共处理 {self.state.items_processed} 个块")
        return False

    async def _get_next(self) -> str:
        if not self._file:
            raise RuntimeError("文件未打开，请使用 async with 语句")

        await asyncio.sleep(0.001)
        chunk = self._file.read(self.chunk_size)
        if not chunk:
            raise StopAsyncIteration

        return chunk


class AsyncListIterator(AsyncBaseIterator[T]):
    def __init__(self, data: Iterable[T], name: str = "AsyncListIterator"):
        self._data = list(data)
        super().__init__(name)
        self.state.total_items = len(self._data)
        logger.info(f"[AsyncListIterator] 数据量: {len(self._data)}")

    async def _get_next(self) -> T:
        if self.state.current_index >= len(self._data):
            raise StopAsyncIteration

        await asyncio.sleep(0.001)
        return self._data[self.state.current_index]


class AsyncPaginationIterator(AsyncBaseIterator[List[T]]):
    def __init__(self, data: Iterable[T], page_size: int = 10, name: str = "AsyncPagination"):
        self._data = list(data)
        self.page_size = page_size
        super().__init__(name)
        self.state.total_items = (len(self._data) + page_size - 1) // page_size
        logger.info(f"[AsyncPaginationIterator] 总数据量: {len(self._data)}, 每页大小: {page_size}, 总页数: {self.state.total_items}")

    async def _get_next(self) -> List[T]:
        if self.state.current_index >= self.state.total_items:
            raise StopAsyncIteration

        start = self.state.current_index * self.page_size
        end = start + self.page_size
        page_data = self._data[start:end]

        await asyncio.sleep(0.001)
        logger.info(f"[AsyncPaginationIterator] 返回第 {self.state.current_index + 1}/{self.state.total_items} 页，共 {len(page_data)} 条")
        return page_data


class AsyncRateLimitedIterator(AsyncBaseIterator[T]):
    def __init__(self, data: Iterable[T], rate: float = 1.0, interval: float = 1.0,
                 name: str = "AsyncRateLimited"):
        self._data_iter = iter(data)
        self.rate = rate
        self.interval = interval
        self._last_yield_time = None
        self._yield_count = 0
        super().__init__(name)
        logger.info(f"[AsyncRateLimitedIterator] 速率: {rate} 个/{interval} 秒")

    async def _get_next(self) -> T:
        try:
            item = next(self._data_iter)
        except StopIteration:
            raise StopAsyncIteration

        now = time.perf_counter()

        if self._last_yield_time is not None and self._yield_count >= self.rate:
            elapsed = now - self._last_yield_time
            wait_time = self.interval - elapsed
            if wait_time > 0:
                logger.debug(f"[AsyncRateLimitedIterator] 限速等待: {wait_time:.3f} 秒")
                await asyncio.sleep(wait_time)
            self._yield_count = 0
            self._last_yield_time = time.perf_counter()
        else:
            if self._last_yield_time is None:
                self._last_yield_time = now

        self._yield_count += 1
        return item


def create_iterator_with_checkpoint(data: Iterable[T],
                                      checkpoint_file: str,
                                      checkpoint_interval: int = 100) -> CheckpointIterator[T]:
    return CheckpointIterator(
        data=data,
        checkpoint_interval=checkpoint_interval,
        state_file=checkpoint_file
    )


def create_persistent_iterator(iterator: Iterator[T],
                                state_file: str,
                                name: str = "Persistent") -> PersistentIteratorWrapper[T]:
    return PersistentIteratorWrapper(
        iterator=iterator,
        state_file=state_file,
        name=name
    )
