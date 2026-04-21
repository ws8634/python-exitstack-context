import logging
import time
import asyncio
import threading
from typing import (Any, Callable, Generator, Iterator, List, Optional,
                    TypeVar, Generic, Union, Dict, Awaitable, AsyncGenerator)
from dataclasses import dataclass, field
from abc import ABC, abstractmethod
from collections.abc import AsyncIterable

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

T = TypeVar('T')
R = TypeVar('R')


@dataclass
class GeneratorState:
    name: str = "Generator"
    items_processed: int = 0
    start_time: Optional[float] = None
    end_time: Optional[float] = None
    error_count: int = 0
    last_error: Optional[str] = None
    paused: bool = False
    stopped: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def elapsed(self) -> float:
        if self.start_time is None:
            return 0.0
        if self.end_time is None:
            return time.perf_counter() - self.start_time
        return self.end_time - self.start_time


class DataPipeline(Generic[T, R]):
    def __init__(self, name: str = "DataPipeline"):
        self.name = name
        self._stages: List[Callable] = []
        self.state = GeneratorState(name=name)
        self._lock = threading.RLock()
        logger.info(f"[DataPipeline] {name} 创建数据流水线")

    def add_stage(self, stage_func: Callable[[T], R]) -> 'DataPipeline[T, R]':
        with self._lock:
            self._stages.append(stage_func)
            logger.info(f"[DataPipeline] {self.name} 添加处理阶段: {stage_func.__name__}")
            return self

    def process(self, data: Iterator[T]) -> Generator[R, None, None]:
        with self._lock:
            self.state.start_time = time.perf_counter()
            self.state.items_processed = 0

        logger.info(f"[DataPipeline] {self.name} 开始处理数据，共 {len(self._stages)} 个阶段")

        for item in data:
            result = item
            for i, stage in enumerate(self._stages):
                try:
                    result = stage(result)
                except Exception as e:
                    with self._lock:
                        self.state.error_count += 1
                        self.state.last_error = str(e)
                    logger.error(f"[DataPipeline] {self.name} 阶段 {i+1} ({stage.__name__}) 处理失败: {e}")
                    raise

            with self._lock:
                self.state.items_processed += 1
            yield result

        with self._lock:
            self.state.end_time = time.perf_counter()
        logger.info(f"[DataPipeline] {self.name} 数据处理完成，共处理 {self.state.items_processed} 项")

    def __call__(self, data: Iterator[T]) -> Generator[R, None, None]:
        return self.process(data)

    def get_stats(self) -> Dict[str, Any]:
        with self._lock:
            return {
                'name': self.name,
                'stages': len(self._stages),
                'items_processed': self.state.items_processed,
                'error_count': self.state.error_count,
                'elapsed': self.state.elapsed
            }


def data_pipeline_builder(*stages: Callable) -> Callable:
    logger.info(f"[data_pipeline_builder] 创建流水线，共 {len(stages)} 个阶段")

    def pipeline(data):
        for item in data:
            result = item
            for stage in stages:
                result = stage(result)
            yield result

    return pipeline


class AsyncDataPipeline(Generic[T, R]):
    def __init__(self, name: str = "AsyncDataPipeline"):
        self.name = name
        self._stages: List[Union[Callable, Callable[[T], Awaitable[R]]]] = []
        self.state = GeneratorState(name=name)
        self._lock = asyncio.Lock()
        logger.info(f"[AsyncDataPipeline] {name} 创建异步数据流水线")

    def add_stage(self, stage_func: Union[Callable, Callable[[T], Awaitable[R]]]) -> 'AsyncDataPipeline[T, R]':
        self._stages.append(stage_func)
        logger.info(f"[AsyncDataPipeline] {self.name} 添加异步处理阶段: {stage_func.__name__}")
        return self

    async def process(self, data: AsyncIterable[T]) -> AsyncGenerator[R, None]:
        async with self._lock:
            self.state.start_time = time.perf_counter()
            self.state.items_processed = 0

        logger.info(f"[AsyncDataPipeline] {self.name} 开始异步处理数据，共 {len(self._stages)} 个阶段")

        async for item in data:
            result = item
            for i, stage in enumerate(self._stages):
                try:
                    if asyncio.iscoroutinefunction(stage):
                        result = await stage(result)
                    else:
                        result = stage(result)
                except Exception as e:
                    async with self._lock:
                        self.state.error_count += 1
                        self.state.last_error = str(e)
                    logger.error(f"[AsyncDataPipeline] {self.name} 阶段 {i+1} 处理失败: {e}")
                    raise

            async with self._lock:
                self.state.items_processed += 1
            yield result

        async with self._lock:
            self.state.end_time = time.perf_counter()
        logger.info(f"[AsyncDataPipeline] {self.name} 异步数据处理完成，共处理 {self.state.items_processed} 项")


class RateLimiter:
    def __init__(self, rate: float = 1.0, interval: float = 1.0, name: str = "RateLimiter"):
        self.rate = rate
        self.interval = interval
        self.name = name
        self._last_yield_time = None
        self._yield_count = 0
        self._total_count = 0
        self.state = GeneratorState(name=name)
        logger.info(f"[RateLimiter] {name} 创建限速生成器，速率: {rate} 个/{interval} 秒")

    def limit(self, data: Iterator[T]) -> Generator[T, None, None]:
        self.state.start_time = time.perf_counter()
        self._last_yield_time = time.time()
        self._yield_count = 0
        self._total_count = 0

        logger.info(f"[RateLimiter] {self.name} 开始限速迭代")

        for item in data:
            current_time = time.time()
            elapsed = current_time - self._last_yield_time

            if self._yield_count >= self.rate:
                wait_time = self.interval - elapsed
                if wait_time > 0:
                    logger.debug(f"[RateLimiter] {self.name} 限速等待: {wait_time:.3f} 秒")
                    time.sleep(wait_time)
                self._yield_count = 0
                self._last_yield_time = time.time()

            yield item
            self._yield_count += 1
            self._total_count += 1

        self.state.end_time = time.perf_counter()
        self.state.items_processed = self._total_count
        logger.info(f"[RateLimiter] {self.name} 限速迭代完成，共产出 {self._total_count} 个元素")

    def __call__(self, data: Iterator[T]) -> Generator[T, None, None]:
        return self.limit(data)


def rate_limited(data: Iterator[T], rate: float = 1.0, interval: float = 1.0) -> Generator[T, None, None]:
    logger.info(f"[rate_limited] 创建限速生成器: {rate} 个/{interval} 秒")

    last_time = time.time()
    count = 0
    total = 0

    for item in data:
        current = time.time()
        elapsed = current - last_time

        if count >= rate:
            wait = interval - elapsed
            if wait > 0:
                time.sleep(wait)
            count = 0
            last_time = time.time()

        yield item
        count += 1
        total += 1

    logger.info(f"[rate_limited] 完成，共产出 {total} 个元素")


class AsyncRateLimiter:
    def __init__(self, rate: float = 1.0, interval: float = 1.0, name: str = "AsyncRateLimiter"):
        self.rate = rate
        self.interval = interval
        self.name = name
        self._last_yield_time = None
        self._yield_count = 0
        self._total_count = 0
        self.state = GeneratorState(name=name)
        logger.info(f"[AsyncRateLimiter] {name} 创建异步限速生成器，速率: {rate} 个/{interval} 秒")

    async def limit(self, data: AsyncIterable[T]) -> AsyncGenerator[T, None]:
        self.state.start_time = time.perf_counter()
        self._last_yield_time = time.time()
        self._yield_count = 0
        self._total_count = 0

        logger.info(f"[AsyncRateLimiter] {self.name} 开始异步限速迭代")

        async for item in data:
            current_time = time.time()
            elapsed = current_time - self._last_yield_time

            if self._yield_count >= self.rate:
                wait_time = self.interval - elapsed
                if wait_time > 0:
                    logger.debug(f"[AsyncRateLimiter] {self.name} 异步限速等待: {wait_time:.3f} 秒")
                    await asyncio.sleep(wait_time)
                self._yield_count = 0
                self._last_yield_time = time.time()

            yield item
            self._yield_count += 1
            self._total_count += 1

        self.state.end_time = time.perf_counter()
        self.state.items_processed = self._total_count
        logger.info(f"[AsyncRateLimiter] {self.name} 异步限速迭代完成，共产出 {self._total_count} 个元素")


async def async_rate_limited(data: AsyncIterable[T], rate: float = 1.0, interval: float = 1.0) -> AsyncGenerator[T, None]:
    logger.info(f"[async_rate_limited] 创建异步限速生成器: {rate} 个/{interval} 秒")

    last_time = time.time()
    count = 0
    total = 0

    async for item in data:
        current = time.time()
        elapsed = current - last_time

        if count >= rate:
            wait = interval - elapsed
            if wait > 0:
                await asyncio.sleep(wait)
            count = 0
            last_time = time.time()

        yield item
        count += 1
        total += 1

    logger.info(f"[async_rate_limited] 完成，共产出 {total} 个元素")


class PausableGenerator:
    def __init__(self, name: str = "Pausable"):
        self.name = name
        self.state = GeneratorState(name=name)
        self._is_paused = False
        self._is_stopped = False
        self._pause_point = 0
        self._total_count = 0
        self._data = None
        self._lock = threading.RLock()
        logger.info(f"[PausableGenerator] {name} 创建可暂停生成器")

    def feed(self, data: Iterator[T]) -> 'PausableGenerator':
        with self._lock:
            self._data = list(data)
            logger.info(f"[PausableGenerator] {self.name} 输入数据: {len(self._data)} 个元素")
            return self

    def pause(self):
        with self._lock:
            self._is_paused = True
            self.state.paused = True
            logger.info(f"[PausableGenerator] {self.name} 在位置 {self._pause_point} 暂停")

    def resume(self):
        with self._lock:
            self._is_paused = False
            self.state.paused = False
            logger.info(f"[PausableGenerator] {self.name} 从位置 {self._pause_point} 恢复")

    def stop(self):
        with self._lock:
            self._is_stopped = True
            self.state.stopped = True
            logger.info(f"[PausableGenerator] {self.name} 停止")

    def generate(self) -> Generator[T, None, None]:
        with self._lock:
            if self._data is None:
                raise RuntimeError("请先调用 feed() 输入数据")

            self.state.start_time = time.perf_counter()
            self._pause_point = 0
            self._total_count = 0
            self._is_stopped = False
            self._is_paused = False

        logger.info(f"[PausableGenerator] {self.name} 开始生成")

        for item in self._data:
            while True:
                with self._lock:
                    if self._is_stopped:
                        logger.info(f"[PausableGenerator] {self.name} 被停止，已产出 {self._total_count} 个元素")
                        return
                    if not self._is_paused:
                        break
                time.sleep(0.1)

            yield item

            with self._lock:
                self._total_count += 1
                self._pause_point = self._total_count
                self.state.items_processed = self._total_count

        with self._lock:
            self.state.end_time = time.perf_counter()
        logger.info(f"[PausableGenerator] {self.name} 生成完成，共产出 {self._total_count} 个元素")

    def __iter__(self) -> Generator[T, None, None]:
        return self.generate()


class CoopPausableGenerator:
    def __init__(self, name: str = "CoopPausable"):
        self.name = name
        self._should_pause = False
        self._should_stop = False
        logger.info(f"[CoopPausableGenerator] {name} 创建协作式可暂停生成器")

    def generate(self, data: Iterator[T]) -> Generator[Union[T, str], Optional[str], None]:
        logger.info(f"[CoopPausableGenerator] {self.name} 开始生成")

        for item in data:
            if self._should_pause:
                logger.info(f"[CoopPausableGenerator] {self.name} 暂停中...")
                while self._should_pause:
                    cmd = yield "PAUSED"
                    if cmd == "RESUME":
                        self._should_pause = False
                        logger.info(f"[CoopPausableGenerator] {self.name} 收到 RESUME 命令")

            if self._should_stop:
                logger.info(f"[CoopPausableGenerator] {self.name} 停止")
                return

            yield item

        logger.info(f"[CoopPausableGenerator] {self.name} 生成完成")

    def signal_pause(self):
        self._should_pause = True
        logger.info(f"[CoopPausableGenerator] {self.name} 发送暂停信号")

    def signal_resume(self):
        self._should_pause = False
        logger.info(f"[CoopPausableGenerator] {self.name} 发送恢复信号")

    def signal_stop(self):
        self._should_stop = True
        logger.info(f"[CoopPausableGenerator] {self.name} 发送停止信号")


class AsyncPausableGenerator:
    def __init__(self, name: str = "AsyncPausable"):
        self.name = name
        self.state = GeneratorState(name=name)
        self._is_paused = False
        self._is_stopped = False
        self._pause_point = 0
        self._total_count = 0
        self._data = None
        self._lock = asyncio.Lock()
        logger.info(f"[AsyncPausableGenerator] {name} 创建异步可暂停生成器")

    def feed(self, data: Iterator[T]) -> 'AsyncPausableGenerator':
        self._data = list(data)
        logger.info(f"[AsyncPausableGenerator] {self.name} 输入数据: {len(self._data)} 个元素")
        return self

    async def pause(self):
        async with self._lock:
            self._is_paused = True
            self.state.paused = True
            logger.info(f"[AsyncPausableGenerator] {self.name} 在位置 {self._pause_point} 暂停")

    async def resume(self):
        async with self._lock:
            self._is_paused = False
            self.state.paused = False
            logger.info(f"[AsyncPausableGenerator] {self.name} 从位置 {self._pause_point} 恢复")

    async def stop(self):
        async with self._lock:
            self._is_stopped = True
            self.state.stopped = True
            logger.info(f"[AsyncPausableGenerator] {self.name} 停止")

    async def generate(self) -> AsyncGenerator[T, None]:
        if self._data is None:
            raise RuntimeError("请先调用 feed() 输入数据")

        self.state.start_time = time.perf_counter()
        self._pause_point = 0
        self._total_count = 0
        self._is_stopped = False
        self._is_paused = False

        logger.info(f"[AsyncPausableGenerator] {self.name} 开始异步生成")

        for item in self._data:
            while True:
                async with self._lock:
                    if self._is_stopped:
                        logger.info(f"[AsyncPausableGenerator] {self.name} 被停止，已产出 {self._total_count} 个元素")
                        return
                    if not self._is_paused:
                        break
                await asyncio.sleep(0.1)

            yield item

            async with self._lock:
                self._total_count += 1
                self._pause_point = self._total_count
                self.state.items_processed = self._total_count

        self.state.end_time = time.perf_counter()
        logger.info(f"[AsyncPausableGenerator] {self.name} 异步生成完成，共产出 {self._total_count} 个元素")


def infinite_counter(start: int = 0, step: int = 1, name: str = "InfiniteCounter"):
    logger.info(f"[infinite_counter] {name} 启动，起始: {start}, 步长: {step}")

    count = start
    yielded = 0

    while True:
        yield count
        count += step
        yielded += 1

        if yielded % 100 == 0:
            logger.info(f"[infinite_counter] {name} 已产出 {yielded} 个值，当前: {count}")


def infinite_fibonacci(name: str = "Fibonacci"):
    logger.info(f"[infinite_fibonacci] {name} 启动")

    a, b = 0, 1
    count = 0

    while True:
        yield a
        a, b = b, a + b
        count += 1

        if count % 50 == 0:
            logger.info(f"[infinite_fibonacci] {name} 已产出 {count} 个斐波那契数")


def infinite_prime(name: str = "Primes"):
    logger.info(f"[infinite_prime] {name} 启动")

    primes = []
    count = 0
    candidate = 2

    while True:
        is_prime = True
        for p in primes:
            if p * p > candidate:
                break
            if candidate % p == 0:
                is_prime = False
                break

        if is_prime:
            yield candidate
            primes.append(candidate)
            count += 1

            if count % 20 == 0:
                logger.info(f"[infinite_prime] {name} 已找到 {count} 个素数，最新: {candidate}")

        candidate += 1 if candidate == 2 else 2


def infinite_random(low: int = 0, high: int = 100, name: str = "Random"):
    import random
    logger.info(f"[infinite_random] {name} 启动，范围: [{low}, {high}]")

    count = 0
    while True:
        value = random.randint(low, high)
        yield value
        count += 1

        if count % 100 == 0:
            logger.info(f"[infinite_random] {name} 已产出 {count} 个随机数")


async def async_infinite_counter(start: int = 0, step: int = 1, name: str = "AsyncCounter"):
    logger.info(f"[async_infinite_counter] {name} 启动，起始: {start}, 步长: {step}")

    count = start
    yielded = 0

    while True:
        await asyncio.sleep(0)
        yield count
        count += step
        yielded += 1

        if yielded % 100 == 0:
            logger.info(f"[async_infinite_counter] {name} 已产出 {yielded} 个值，当前: {count}")


class GeneratorComposer:
    def __init__(self, name: str = "Composer"):
        self.name = name
        self._generators: List[Generator] = []
        logger.info(f"[GeneratorComposer] {name} 创建生成器组合器")

    def add_generator(self, gen: Generator) -> 'GeneratorComposer':
        self._generators.append(gen)
        logger.info(f"[GeneratorComposer] {self.name} 添加生成器")
        return self

    def chain(self) -> Generator:
        logger.info(f"[GeneratorComposer] {self.name} 开始链式执行")

        for i, gen in enumerate(self._generators):
            logger.info(f"[GeneratorComposer] {self.name} 执行第 {i+1} 个生成器")
            try:
                while True:
                    yield next(gen)
            except StopIteration:
                logger.info(f"[GeneratorComposer] {self.name} 第 {i+1} 个生成器完成")
                continue

        logger.info(f"[GeneratorComposer] {self.name} 所有生成器执行完成")

    def round_robin(self) -> Generator:
        logger.info(f"[GeneratorComposer] {self.name} 开始轮询执行")

        while self._generators:
            for i, gen in enumerate(self._generators[:]):
                try:
                    yield next(gen)
                except StopIteration:
                    self._generators.remove(gen)
                    logger.info(f"[GeneratorComposer] {self.name} 生成器 {i+1} 已耗尽")

        logger.info(f"[GeneratorComposer] {self.name} 轮询执行完成")

    def zip(self) -> Generator:
        logger.info(f"[GeneratorComposer] {self.name} 开始 zip 执行")

        while True:
            items = []
            for gen in self._generators:
                try:
                    items.append(next(gen))
                except StopIteration:
                    logger.info(f"[GeneratorComposer] {self.name} 有生成器已耗尽，停止 zip")
                    return
            yield tuple(items)

        logger.info(f"[GeneratorComposer] {self.name} zip 执行完成")


class AsyncGeneratorComposer:
    def __init__(self, name: str = "AsyncComposer"):
        self.name = name
        self._generators: List[AsyncGenerator] = []
        logger.info(f"[AsyncGeneratorComposer] {name} 创建异步生成器组合器")

    def add_generator(self, gen: AsyncGenerator) -> 'AsyncGeneratorComposer':
        self._generators.append(gen)
        logger.info(f"[AsyncGeneratorComposer] {self.name} 添加异步生成器")
        return self

    async def chain(self) -> AsyncGenerator:
        logger.info(f"[AsyncGeneratorComposer] {self.name} 开始异步链式执行")

        for i, gen in enumerate(self._generators):
            logger.info(f"[AsyncGeneratorComposer] {self.name} 执行第 {i+1} 个异步生成器")
            try:
                async for item in gen:
                    yield item
            except StopAsyncIteration:
                logger.info(f"[AsyncGeneratorComposer] {self.name} 第 {i+1} 个异步生成器完成")
                continue

        logger.info(f"[AsyncGeneratorComposer] {self.name} 所有异步生成器执行完成")


def transform_pipeline(data: Iterator[T],
                        *transforms: Callable) -> Generator:
    logger.info(f"[transform_pipeline] 创建转换流水线，共 {len(transforms)} 个转换")

    for item in data:
        result = item
        for i, transform in enumerate(transforms):
            try:
                result = transform(result)
            except Exception as e:
                logger.error(f"[transform_pipeline] 转换 {i+1} 失败: {e}")
                raise
        yield result

    logger.info(f"[transform_pipeline] 转换完成")


async def async_transform_pipeline(data: AsyncIterable[T],
                                    *transforms: Callable) -> AsyncGenerator:
    logger.info(f"[async_transform_pipeline] 创建异步转换流水线，共 {len(transforms)} 个转换")

    async for item in data:
        result = item
        for i, transform in enumerate(transforms):
            try:
                if asyncio.iscoroutinefunction(transform):
                    result = await transform(result)
                else:
                    result = transform(result)
            except Exception as e:
                logger.error(f"[async_transform_pipeline] 转换 {i+1} 失败: {e}")
                raise
        yield result

    logger.info(f"[async_transform_pipeline] 异步转换完成")


def batch_generator(data: Iterator[T], batch_size: int = 10) -> Generator[List[T], None, None]:
    logger.info(f"[batch_generator] 创建批量生成器，批量大小: {batch_size}")

    batch = []
    count = 0

    for item in data:
        batch.append(item)
        if len(batch) >= batch_size:
            count += 1
            yield batch
            batch = []

    if batch:
        count += 1
        yield batch

    logger.info(f"[batch_generator] 完成，共 {count} 批")


async def async_batch_generator(data: AsyncIterable[T], batch_size: int = 10) -> AsyncGenerator[List[T], None]:
    logger.info(f"[async_batch_generator] 创建异步批量生成器，批量大小: {batch_size}")

    batch = []
    count = 0

    async for item in data:
        batch.append(item)
        if len(batch) >= batch_size:
            count += 1
            yield batch
            batch = []

    if batch:
        count += 1
        yield batch

    logger.info(f"[async_batch_generator] 完成，共 {count} 批")


def sliding_window(data: Iterator[T], window_size: int = 3) -> Generator[List[T], None, None]:
    logger.info(f"[sliding_window] 创建滑动窗口生成器，窗口大小: {window_size}")

    window = []
    count = 0

    for item in data:
        window.append(item)
        if len(window) > window_size:
            window.pop(0)
        if len(window) == window_size:
            count += 1
            yield window.copy()

    logger.info(f"[sliding_window] 完成，共 {count} 个窗口")


async def async_sliding_window(data: AsyncIterable[T], window_size: int = 3) -> AsyncGenerator[List[T], None]:
    logger.info(f"[async_sliding_window] 创建异步滑动窗口生成器，窗口大小: {window_size}")

    window = []
    count = 0

    async for item in data:
        window.append(item)
        if len(window) > window_size:
            window.pop(0)
        if len(window) == window_size:
            count += 1
            yield window.copy()

    logger.info(f"[async_sliding_window] 完成，共 {count} 个窗口")


class ParallelProcessor:
    def __init__(self, max_workers: int = 4, name: str = "ParallelProcessor"):
        self.max_workers = max_workers
        self.name = name
        self._lock = threading.Lock()
        self.state = GeneratorState(name=name)
        logger.info(f"[ParallelProcessor] {name} 创建并行处理器，最大工作线程: {max_workers}")

    def process(self, data: Iterator[T],
                processor: Callable[[T], R]) -> Generator[R, None, None]:
        from concurrent.futures import ThreadPoolExecutor, as_completed

        self.state.start_time = time.perf_counter()
        logger.info(f"[ParallelProcessor] {self.name} 开始并行处理，使用 {self.max_workers} 个线程")

        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = {executor.submit(processor, item): item for item in data}

            for future in as_completed(futures):
                try:
                    result = future.result()
                    with self._lock:
                        self.state.items_processed += 1
                    yield result
                except Exception as e:
                    with self._lock:
                        self.state.error_count += 1
                        self.state.last_error = str(e)
                    logger.error(f"[ParallelProcessor] {self.name} 任务执行失败: {e}")
                    raise

        self.state.end_time = time.perf_counter()
        logger.info(f"[ParallelProcessor] {self.name} 并行处理完成，共处理 {self.state.items_processed} 项")


class AsyncParallelProcessor:
    def __init__(self, max_concurrent: int = 4, name: str = "AsyncParallelProcessor"):
        self.max_concurrent = max_concurrent
        self.name = name
        self._semaphore = asyncio.Semaphore(max_concurrent)
        self.state = GeneratorState(name=name)
        logger.info(f"[AsyncParallelProcessor] {name} 创建异步并行处理器，最大并发: {max_concurrent}")

    async def process(self, data: AsyncIterable[T],
                      processor: Callable[[T], Awaitable[R]]) -> AsyncGenerator[R, None]:
        self.state.start_time = time.perf_counter()
        logger.info(f"[AsyncParallelProcessor] {self.name} 开始异步并行处理，最大并发: {self.max_concurrent}")

        async def process_with_semaphore(item: T) -> R:
            async with self._semaphore:
                return await processor(item)

        tasks = []
        async for item in data:
            task = asyncio.create_task(process_with_semaphore(item))
            tasks.append(task)

        for completed_task in asyncio.as_completed(tasks):
            try:
                result = await completed_task
                self.state.items_processed += 1
                yield result
            except Exception as e:
                self.state.error_count += 1
                self.state.last_error = str(e)
                logger.error(f"[AsyncParallelProcessor] {self.name} 异步任务执行失败: {e}")
                raise

        self.state.end_time = time.perf_counter()
        logger.info(f"[AsyncParallelProcessor] {self.name} 异步并行处理完成，共处理 {self.state.items_processed} 项")
