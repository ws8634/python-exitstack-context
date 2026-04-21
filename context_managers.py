import time
import logging
import threading
import tracemalloc
import asyncio
import json
import os
from contextlib import contextmanager, ExitStack, asynccontextmanager
from typing import Any, Callable, Optional, Dict, List, TypeVar, Generic, Union, Coroutine
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, asdict
from datetime import datetime

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

T = TypeVar('T')


@dataclass
class ResourceStats:
    created_at: float = field(default_factory=time.perf_counter)
    released_at: Optional[float] = None
    error_count: int = 0
    last_error: Optional[str] = None
    usage_count: int = 0

    @property
    def elapsed(self) -> float:
        if self.released_at is None:
            return time.perf_counter() - self.created_at
        return self.released_at - self.created_at

    def to_dict(self) -> Dict[str, Any]:
        return {
            'created_at': self.created_at,
            'released_at': self.released_at,
            'error_count': self.error_count,
            'last_error': self.last_error,
            'usage_count': self.usage_count,
            'elapsed': self.elapsed
        }


class BaseContext(ABC):
    def __init__(self, name: str):
        self.name = name
        self.stats = ResourceStats()
        self._entered = False
        self._exited = False
        self._lock = threading.RLock()
        logger.info(f"[{self.__class__.__name__}] 创建上下文管理器: {name}")

    @abstractmethod
    def _enter(self) -> Any:
        pass

    @abstractmethod
    def _exit(self, exc_type, exc_val, exc_tb) -> bool:
        pass

    def __enter__(self):
        with self._lock:
            if self._entered:
                raise RuntimeError(f"上下文管理器 {self.name} 已被进入")
            self._entered = True
            self.stats.usage_count += 1
            logger.info(f"[{self.__class__.__name__}] {self.name} 进入上下文")
            try:
                return self._enter()
            except Exception as e:
                self.stats.error_count += 1
                self.stats.last_error = str(e)
                logger.error(f"[{self.__class__.__name__}] {self.name} 进入上下文失败: {e}")
                raise

    def __exit__(self, exc_type, exc_val, exc_tb):
        with self._lock:
            if not self._entered or self._exited:
                return False
            self._exited = True
            self.stats.released_at = time.perf_counter()

            if exc_type:
                self.stats.error_count += 1
                self.stats.last_error = f"{exc_type.__name__}: {exc_val}"
                logger.error(f"[{self.__class__.__name__}] {self.name} 捕获异常: {exc_type.__name__}: {exc_val}")

            logger.info(f"[{self.__class__.__name__}] {self.name} 退出上下文，耗时: {self.stats.elapsed:.6f}秒")
            return self._exit(exc_type, exc_val, exc_tb)

    def get_stats(self) -> Dict[str, Any]:
        return {
            'name': self.name,
            'entered': self._entered,
            'exited': self._exited,
            'stats': self.stats.to_dict()
        }


class SafeFileContext(BaseContext):
    def __init__(self, file_path: str, mode: str = 'r', encoding: str = 'utf-8'):
        super().__init__(f"File:{file_path}")
        self.file_path = file_path
        self.mode = mode
        self.encoding = encoding
        self.file = None

    def _enter(self) -> Any:
        logger.info(f"[SafeFileContext] 打开文件: {self.file_path}, 模式: {self.mode}")
        self.file = open(self.file_path, self.mode, encoding=self.encoding)
        logger.info(f"[SafeFileContext] 文件已成功打开")
        return self.file

    def _exit(self, exc_type, exc_val, exc_tb) -> bool:
        if self.file:
            try:
                self.file.close()
                logger.info(f"[SafeFileContext] 文件已关闭: {self.file_path}")
            except Exception as e:
                logger.error(f"[SafeFileContext] 文件关闭失败: {e}")
        return False


class TimerContext(BaseContext):
    def __init__(self, name: str = "Timer"):
        super().__init__(name)
        self.start_time = None
        self.end_time = None

    def _enter(self) -> 'TimerContext':
        self.start_time = time.perf_counter()
        logger.info(f"[TimerContext] {self.name} 开始计时")
        return self

    def _exit(self, exc_type, exc_val, exc_tb) -> bool:
        self.end_time = time.perf_counter()
        elapsed = self.elapsed
        logger.info(f"[TimerContext] {self.name} 结束，耗时: {elapsed:.6f} 秒")
        return False

    @property
    def elapsed(self):
        if self.start_time is None:
            return 0
        if self.end_time is None:
            return time.perf_counter() - self.start_time
        return self.end_time - self.start_time


class ExceptionHandlerContext(BaseContext):
    def __init__(self, name: str = "ExceptionHandler", reraise: bool = False,
                 callback: Optional[Callable] = None):
        super().__init__(name)
        self.reraise = reraise
        self.callback = callback
        self.exceptions: List[Exception] = []

    def _enter(self) -> 'ExceptionHandlerContext':
        logger.info(f"[ExceptionHandlerContext] 进入异常保护上下文: {self.name}")
        return self

    def _exit(self, exc_type, exc_val, exc_tb) -> bool:
        if exc_type:
            self.exceptions.append(exc_val)
            exception_info = {
                'type': exc_type.__name__,
                'value': str(exc_val),
                'timestamp': datetime.now().isoformat()
            }

            if self.callback:
                try:
                    self.callback(exception_info)
                    logger.info(f"[ExceptionHandlerContext] 异常回调已执行")
                except Exception as e:
                    logger.error(f"[ExceptionHandlerContext] 回调执行失败: {e}")

            return not self.reraise
        return False

    def get_exception_count(self) -> int:
        return len(self.exceptions)


class ThreadLockContext(BaseContext):
    def __init__(self, lock: Optional[threading.Lock] = None, timeout: float = -1):
        super().__init__("ThreadLock")
        self.lock = lock if lock else threading.Lock()
        self.timeout = timeout
        self.acquired = False

    def _enter(self) -> threading.Lock:
        logger.info(f"[ThreadLockContext] 尝试获取锁，超时: {self.timeout}s")
        if self.timeout > 0:
            self.acquired = self.lock.acquire(timeout=self.timeout)
        else:
            self.acquired = self.lock.acquire()

        if self.acquired:
            logger.info(f"[ThreadLockContext] 锁获取成功")
        else:
            logger.warning(f"[ThreadLockContext] 锁获取超时")
        return self.lock

    def _exit(self, exc_type, exc_val, exc_tb) -> bool:
        if self.acquired:
            try:
                self.lock.release()
                logger.info(f"[ThreadLockContext] 锁已释放")
            except Exception as e:
                logger.error(f"[ThreadLockContext] 锁释放失败: {e}")
        return False


class DatabaseConnection:
    def __init__(self, conn_id: int):
        self.conn_id = conn_id
        self.is_connected = False
        self._lock = threading.RLock()
        self.usage_count = 0
        self.created_at = time.perf_counter()
        logger.info(f"[DatabaseConnection] 创建连接对象 #{conn_id}")

    def connect(self):
        with self._lock:
            logger.info(f"[DatabaseConnection] 连接 #{self.conn_id} 正在建立连接...")
            time.sleep(0.1)
            self.is_connected = True
            logger.info(f"[DatabaseConnection] 连接 #{self.conn_id} 已成功建立")
            return self

    def close(self):
        with self._lock:
            logger.info(f"[DatabaseConnection] 连接 #{self.conn_id} 正在关闭...")
            self.is_connected = False
            logger.info(f"[DatabaseConnection] 连接 #{self.conn_id} 已关闭")

    def execute(self, query: str):
        with self._lock:
            if not self.is_connected:
                raise ConnectionError("连接未建立")
            self.usage_count += 1
            logger.info(f"[DatabaseConnection] 连接 #{self.conn_id} 执行查询 (#{self.usage_count}): {query}")
            time.sleep(0.05)
            return f"Result for: {query}"


class DatabaseConnectionPool:
    _instance = None
    _lock = threading.Lock()

    def __new__(cls, max_connections: int = 5):
        if not cls._instance:
            with cls._lock:
                if not cls._instance:
                    cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self, max_connections: int = 5):
        if hasattr(self, '_initialized') and self._initialized:
            return
        self.max_connections = max_connections
        self._pool: List[DatabaseConnection] = []
        self._available: List[DatabaseConnection] = []
        self._in_use: Dict[int, DatabaseConnection] = {}
        self._next_id = 1
        self._pool_lock = threading.RLock()
        self._peak_usage = 0
        self._initialized = True
        logger.info(f"[DatabaseConnectionPool] 创建连接池，最大连接数: {max_connections}")

    def _create_connection(self) -> DatabaseConnection:
        with self._pool_lock:
            if len(self._pool) >= self.max_connections:
                raise RuntimeError("连接池已满")
            conn = DatabaseConnection(self._next_id)
            self._next_id += 1
            self._pool.append(conn)
            logger.info(f"[DatabaseConnectionPool] 创建新连接 #{conn.conn_id}，池大小: {len(self._pool)}")
            return conn

    def acquire(self, timeout: float = 5.0) -> DatabaseConnection:
        start_time = time.perf_counter()
        while True:
            with self._pool_lock:
                if self._available:
                    conn = self._available.pop()
                    logger.info(f"[DatabaseConnectionPool] 复用连接 #{conn.conn_id}")
                else:
                    if len(self._pool) < self.max_connections:
                        conn = self._create_connection()
                        conn.connect()
                    else:
                        elapsed = time.perf_counter() - start_time
                        if elapsed > timeout:
                            raise RuntimeError(f"连接池获取超时，已等待 {elapsed:.2f} 秒")
                        time.sleep(0.1)
                        continue

                self._in_use[conn.conn_id] = conn
                current_usage = len(self._in_use)
                if current_usage > self._peak_usage:
                    self._peak_usage = current_usage
                logger.info(f"[DatabaseConnectionPool] 连接 #{conn.conn_id} 已分配，使用中: {current_usage}/{self.max_connections}")
                return conn

    def release(self, conn: DatabaseConnection):
        with self._pool_lock:
            if conn.conn_id in self._in_use:
                del self._in_use[conn.conn_id]
                self._available.append(conn)
                logger.info(f"[DatabaseConnectionPool] 连接 #{conn.conn_id} 已归还，可用: {len(self._available)}")
            else:
                logger.warning(f"[DatabaseConnectionPool] 尝试归还不属于当前池的连接 #{conn.conn_id}")

    def get_stats(self) -> Dict[str, Any]:
        with self._pool_lock:
            return {
                'max_connections': self.max_connections,
                'total_connections': len(self._pool),
                'available': len(self._available),
                'in_use': len(self._in_use),
                'peak_usage': self._peak_usage,
                'connection_ids': [c.conn_id for c in self._pool]
            }


class DatabaseConnectionContext(BaseContext):
    def __init__(self, pool: Optional[DatabaseConnectionPool] = None, acquire_timeout: float = 5.0):
        super().__init__("DBConnection")
        self.pool = pool if pool else DatabaseConnectionPool()
        self.connection = None
        self.acquire_timeout = acquire_timeout

    def _enter(self) -> DatabaseConnection:
        logger.info(f"[DatabaseConnectionContext] 从连接池获取连接 (超时: {self.acquire_timeout}s)...")
        self.connection = self.pool.acquire(timeout=self.acquire_timeout)
        logger.info(f"[DatabaseConnectionContext] 连接获取成功，连接ID: {self.connection.conn_id}")
        return self.connection

    def _exit(self, exc_type, exc_val, exc_tb) -> bool:
        logger.info(f"[DatabaseConnectionContext] 准备归还连接...")
        if self.connection:
            try:
                self.pool.release(self.connection)
                logger.info(f"[DatabaseConnectionContext] 连接已归还")
            except Exception as e:
                logger.error(f"[DatabaseConnectionContext] 连接归还失败: {e}")
        return False


class MemoryMonitorContext(BaseContext):
    def __init__(self, name: str = "MemoryMonitor"):
        super().__init__(name)
        self.start_mem = None
        self.end_mem = None

    def _enter(self) -> 'MemoryMonitorContext':
        tracemalloc.start()
        self.start_mem = tracemalloc.get_traced_memory()
        logger.info(f"[MemoryMonitorContext] {self.name} 开始监控，当前内存: {self.start_mem[0] / 1024:.2f} KB")
        return self

    def _exit(self, exc_type, exc_val, exc_tb) -> bool:
        self.end_mem = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        logger.info(f"[MemoryMonitorContext] {self.name} 结束监控")
        logger.info(f"[MemoryMonitorContext] 起始内存: {self.start_mem[0] / 1024:.2f} KB")
        logger.info(f"[MemoryMonitorContext] 结束内存: {self.end_mem[0] / 1024:.2f} KB")
        logger.info(f"[MemoryMonitorContext] 内存变化: {(self.end_mem[0] - self.start_mem[0]) / 1024:.2f} KB")
        return False

    @property
    def current_memory(self):
        if tracemalloc.is_tracing():
            return tracemalloc.get_traced_memory()[0]
        return 0


class NestedContextManager(BaseContext):
    def __init__(self, name: str = "Nested"):
        super().__init__(name)
        self.stack = ExitStack()
        self._contexts: List[Any] = []

    def _enter(self) -> ExitStack:
        logger.info(f"[NestedContextManager] {self.name} 进入上下文，准备管理多个上下文...")
        return self.stack

    def _exit(self, exc_type, exc_val, exc_tb) -> bool:
        logger.info(f"[NestedContextManager] {self.name} 退出上下文，清理所有资源...")
        return self.stack.__exit__(exc_type, exc_val, exc_tb)

    def enter_context(self, context_manager: Any) -> Any:
        result = self.stack.enter_context(context_manager)
        self._contexts.append(context_manager)
        return result


@contextmanager
def timer_context(name: str = "Timer"):
    start = time.perf_counter()
    logger.info(f"[timer_context] {name} 开始 (生成器方式)")
    try:
        yield
    finally:
        elapsed = time.perf_counter() - start
        logger.info(f"[timer_context] {name} 结束，耗时: {elapsed:.6f} 秒")


@contextmanager
def safe_logger(name: str = "LoggerContext"):
    logger.info(f"[safe_logger] {name} 上下文开始")
    try:
        yield
    except Exception as e:
        logger.error(f"[safe_logger] {name} 捕获异常: {type(e).__name__}: {e}")
        raise
    finally:
        logger.info(f"[safe_logger] {name} 上下文结束")


class SharedCounter:
    def __init__(self, initial: int = 0, name: str = "SharedCounter"):
        self._value = initial
        self.name = name
        self._lock = threading.RLock()
        self._history: List[Dict[str, Any]] = []
        logger.info(f"[SharedCounter] {name} 创建共享计数器，初始值: {initial}")

    @property
    def value(self) -> int:
        with self._lock:
            return self._value

    def increment(self, amount: int = 1) -> int:
        with self._lock:
            old_value = self._value
            self._value += amount
            self._history.append({
                'action': 'increment',
                'old': old_value,
                'new': self._value,
                'thread': threading.current_thread().name,
                'timestamp': time.perf_counter()
            })
            return self._value

    def decrement(self, amount: int = 1) -> int:
        return self.increment(-amount)

    def get_stats(self) -> Dict[str, Any]:
        with self._lock:
            return {
                'current_value': self._value,
                'total_operations': len(self._history),
                'history_sample': self._history[-5:] if len(self._history) > 5 else self._history
            }


class AsyncBaseContext:
    def __init__(self, name: str):
        self.name = name
        self.stats = ResourceStats()
        self._entered = False
        self._exited = False
        self._lock = asyncio.Lock()
        logger.info(f"[{self.__class__.__name__}] 创建异步上下文管理器: {name}")

    async def __aenter__(self):
        async with self._lock:
            if self._entered:
                raise RuntimeError(f"异步上下文管理器 {self.name} 已被进入")
            self._entered = True
            self.stats.usage_count += 1
            logger.info(f"[AsyncBaseContext] {self.name} 进入异步上下文")
            try:
                return await self._aenter()
            except Exception as e:
                self.stats.error_count += 1
                self.stats.last_error = str(e)
                logger.error(f"[AsyncBaseContext] {self.name} 进入上下文失败: {e}")
                raise

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        async with self._lock:
            if not self._entered or self._exited:
                return False
            self._exited = True
            self.stats.released_at = time.perf_counter()

            if exc_type:
                self.stats.error_count += 1
                self.stats.last_error = f"{exc_type.__name__}: {exc_val}"
                logger.error(f"[AsyncBaseContext] {self.name} 捕获异常: {exc_type.__name__}: {exc_val}")

            logger.info(f"[AsyncBaseContext] {self.name} 退出异步上下文，耗时: {self.stats.elapsed:.6f}秒")
            return await self._aexit(exc_type, exc_val, exc_tb)

    async def _aenter(self) -> Any:
        return self

    async def _aexit(self, exc_type, exc_val, exc_tb) -> bool:
        return False


class AsyncSafeFileContext(AsyncBaseContext):
    def __init__(self, file_path: str, mode: str = 'r', encoding: str = 'utf-8'):
        super().__init__(f"AsyncFile:{file_path}")
        self.file_path = file_path
        self.mode = mode
        self.encoding = encoding
        self.file = None
        self._buffer = ""
        self._write_buffer = []

    async def _aenter(self) -> 'AsyncSafeFileContext':
        logger.info(f"[AsyncSafeFileContext] 异步打开文件: {self.file_path}, 模式: {self.mode}")
        await asyncio.sleep(0.01)
        self.file = open(self.file_path, self.mode, encoding=self.encoding)
        logger.info(f"[AsyncSafeFileContext] 文件已成功打开")
        return self

    async def _aexit(self, exc_type, exc_val, exc_tb) -> bool:
        if self.file:
            if 'w' in self.mode or 'a' in self.mode:
                await self.flush()
            try:
                self.file.close()
                logger.info(f"[AsyncSafeFileContext] 文件已关闭: {self.file_path}")
            except Exception as e:
                logger.error(f"[AsyncSafeFileContext] 文件关闭失败: {e}")
        return False

    async def read(self, size: int = -1) -> str:
        await asyncio.sleep(0.001)
        if self.file:
            return self.file.read(size)
        return ""

    async def readline(self) -> str:
        await asyncio.sleep(0.001)
        if self.file:
            return self.file.readline()
        return ""

    async def readlines(self) -> List[str]:
        await asyncio.sleep(0.001)
        if self.file:
            return self.file.readlines()
        return []

    async def write(self, data: str) -> int:
        await asyncio.sleep(0.001)
        self._write_buffer.append(data)
        if len(self._write_buffer) > 100:
            await self.flush()
        return len(data)

    async def writelines(self, lines: List[str]) -> None:
        for line in lines:
            await self.write(line)

    async def flush(self) -> None:
        if self.file and self._write_buffer:
            data = ''.join(self._write_buffer)
            self.file.write(data)
            self.file.flush()
            self._write_buffer = []
            logger.info(f"[AsyncSafeFileContext] 刷新缓冲区，写入 {len(data)} 字符")


class AsyncTimerContext(AsyncBaseContext):
    def __init__(self, name: str = "AsyncTimer"):
        super().__init__(name)
        self.start_time = None
        self.end_time = None

    async def _aenter(self) -> 'AsyncTimerContext':
        self.start_time = time.perf_counter()
        logger.info(f"[AsyncTimerContext] {self.name} 开始异步计时")
        return self

    async def _aexit(self, exc_type, exc_val, exc_tb) -> bool:
        self.end_time = time.perf_counter()
        elapsed = self.elapsed
        logger.info(f"[AsyncTimerContext] {self.name} 结束，耗时: {elapsed:.6f} 秒")
        return False

    @property
    def elapsed(self) -> float:
        if self.start_time is None:
            return 0
        if self.end_time is None:
            return time.perf_counter() - self.start_time
        return self.end_time - self.start_time


class AsyncMemoryMonitorContext(AsyncBaseContext):
    def __init__(self, name: str = "AsyncMemoryMonitor"):
        super().__init__(name)
        self.start_mem = None
        self.end_mem = None

    async def _aenter(self) -> 'AsyncMemoryMonitorContext':
        tracemalloc.start()
        self.start_mem = tracemalloc.get_traced_memory()
        logger.info(f"[AsyncMemoryMonitorContext] {self.name} 开始监控，当前内存: {self.start_mem[0] / 1024:.2f} KB")
        return self

    async def _aexit(self, exc_type, exc_val, exc_tb) -> bool:
        self.end_mem = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        logger.info(f"[AsyncMemoryMonitorContext] {self.name} 结束监控")
        logger.info(f"[AsyncMemoryMonitorContext] 起始内存: {self.start_mem[0] / 1024:.2f} KB")
        logger.info(f"[AsyncMemoryMonitorContext] 结束内存: {self.end_mem[0] / 1024:.2f} KB")
        logger.info(f"[AsyncMemoryMonitorContext] 内存变化: {(self.end_mem[0] - self.start_mem[0]) / 1024:.2f} KB")
        return False


class AsyncLockContext(AsyncBaseContext):
    def __init__(self, lock: Optional[asyncio.Lock] = None):
        super().__init__("AsyncLock")
        self.lock = lock if lock else asyncio.Lock()
        self.acquired = False

    async def _aenter(self) -> asyncio.Lock:
        logger.info(f"[AsyncLockContext] 尝试获取异步锁...")
        await self.lock.acquire()
        self.acquired = True
        logger.info(f"[AsyncLockContext] 异步锁获取成功")
        return self.lock

    async def _aexit(self, exc_type, exc_val, exc_tb) -> bool:
        if self.acquired:
            try:
                self.lock.release()
                logger.info(f"[AsyncLockContext] 异步锁已释放")
            except Exception as e:
                logger.error(f"[AsyncLockContext] 锁释放失败: {e}")
        return False


class AsyncDatabaseConnection:
    def __init__(self, conn_id: int):
        self.conn_id = conn_id
        self.is_connected = False
        self._lock = asyncio.Lock()
        self.usage_count = 0
        logger.info(f"[AsyncDatabaseConnection] 创建异步连接对象 #{conn_id}")

    async def connect(self):
        async with self._lock:
            logger.info(f"[AsyncDatabaseConnection] 异步连接 #{self.conn_id} 正在建立连接...")
            await asyncio.sleep(0.1)
            self.is_connected = True
            logger.info(f"[AsyncDatabaseConnection] 异步连接 #{self.conn_id} 已成功建立")
            return self

    async def close(self):
        async with self._lock:
            logger.info(f"[AsyncDatabaseConnection] 异步连接 #{self.conn_id} 正在关闭...")
            self.is_connected = False
            logger.info(f"[AsyncDatabaseConnection] 异步连接 #{self.conn_id} 已关闭")

    async def execute(self, query: str):
        async with self._lock:
            if not self.is_connected:
                raise ConnectionError("连接未建立")
            self.usage_count += 1
            logger.info(f"[AsyncDatabaseConnection] 异步连接 #{self.conn_id} 执行查询 (#{self.usage_count}): {query}")
            await asyncio.sleep(0.05)
            return f"Async Result for: {query}"


class AsyncDatabaseConnectionPool:
    _instance = None
    _lock = asyncio.Lock()

    def __new__(cls, max_connections: int = 5):
        if not cls._instance:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self, max_connections: int = 5):
        if hasattr(self, '_initialized') and self._initialized:
            return
        self.max_connections = max_connections
        self._pool: List[AsyncDatabaseConnection] = []
        self._available: List[AsyncDatabaseConnection] = []
        self._in_use: Dict[int, AsyncDatabaseConnection] = {}
        self._next_id = 1
        self._pool_lock = asyncio.Lock()
        self._initialized = True
        logger.info(f"[AsyncDatabaseConnectionPool] 创建异步连接池，最大连接数: {max_connections}")

    async def _create_connection(self, conn_id: int) -> AsyncDatabaseConnection:
        conn = AsyncDatabaseConnection(conn_id)
        logger.info(f"[AsyncDatabaseConnection] 异步连接 #{conn_id} 正在建立连接...")
        await asyncio.sleep(0.1)
        conn.is_connected = True
        logger.info(f"[AsyncDatabaseConnection] 异步连接 #{conn_id} 已成功建立")
        return conn

    async def acquire(self, timeout: float = 5.0) -> AsyncDatabaseConnection:
        start_time = time.perf_counter()
        while True:
            conn = None
            need_create = False
            new_conn_id = None
            
            async with self._pool_lock:
                if self._available:
                    conn = self._available.pop()
                    logger.info(f"[AsyncDatabaseConnectionPool] 复用异步连接 #{conn.conn_id}")
                elif len(self._pool) < self.max_connections:
                    need_create = True
                    new_conn_id = self._next_id
                    self._next_id += 1
            
            if need_create:
                conn = await self._create_connection(new_conn_id)
                async with self._pool_lock:
                    self._pool.append(conn)
                    logger.info(f"[AsyncDatabaseConnectionPool] 创建新异步连接 #{new_conn_id}，池大小: {len(self._pool)}")
            
            if conn is None:
                elapsed = time.perf_counter() - start_time
                if elapsed > timeout:
                    raise RuntimeError(f"异步连接池获取超时，已等待 {elapsed:.2f} 秒")
                await asyncio.sleep(0.1)
                continue

            async with self._pool_lock:
                self._in_use[conn.conn_id] = conn
                logger.info(f"[AsyncDatabaseConnectionPool] 异步连接 #{conn.conn_id} 已分配，使用中: {len(self._in_use)}/{self.max_connections}")
            return conn

    async def release(self, conn: AsyncDatabaseConnection):
        async with self._pool_lock:
            if conn.conn_id in self._in_use:
                del self._in_use[conn.conn_id]
                self._available.append(conn)
                logger.info(f"[AsyncDatabaseConnectionPool] 异步连接 #{conn.conn_id} 已归还，可用: {len(self._available)}")
            else:
                logger.warning(f"[AsyncDatabaseConnectionPool] 尝试归还不属于当前池的异步连接 #{conn.conn_id}")


class AsyncDatabaseConnectionContext(AsyncBaseContext):
    def __init__(self, pool: Optional[AsyncDatabaseConnectionPool] = None):
        super().__init__("AsyncDBConnection")
        self.pool = pool if pool else AsyncDatabaseConnectionPool()
        self.connection = None

    async def _aenter(self) -> AsyncDatabaseConnection:
        logger.info(f"[AsyncDatabaseConnectionContext] 从异步连接池获取连接...")
        self.connection = await self.pool.acquire()
        logger.info(f"[AsyncDatabaseConnectionContext] 异步连接获取成功，连接ID: {self.connection.conn_id}")
        return self.connection

    async def _aexit(self, exc_type, exc_val, exc_tb) -> bool:
        logger.info(f"[AsyncDatabaseConnectionContext] 准备归还异步连接...")
        if self.connection:
            try:
                await self.pool.release(self.connection)
                logger.info(f"[AsyncDatabaseConnectionContext] 异步连接已归还")
            except Exception as e:
                logger.error(f"[AsyncDatabaseConnectionContext] 异步连接归还失败: {e}")
        return False


@asynccontextmanager
async def async_timer_context(name: str = "AsyncTimer"):
    start = time.perf_counter()
    logger.info(f"[async_timer_context] {name} 开始 (异步生成器方式)")
    try:
        yield
    finally:
        elapsed = time.perf_counter() - start
        logger.info(f"[async_timer_context] {name} 结束，耗时: {elapsed:.6f} 秒")


@asynccontextmanager
async def async_safe_logger(name: str = "AsyncLoggerContext"):
    logger.info(f"[async_safe_logger] {name} 异步上下文开始")
    try:
        yield
    except Exception as e:
        logger.error(f"[async_safe_logger] {name} 捕获异常: {type(e).__name__}: {e}")
        raise
    finally:
        logger.info(f"[async_safe_logger] {name} 异步上下文结束")


class AsyncNestedContextManager(AsyncBaseContext):
    def __init__(self, name: str = "AsyncNested"):
        super().__init__(name)
        self._contexts: List[Any] = []

    async def _aenter(self) -> 'AsyncNestedContextManager':
        logger.info(f"[AsyncNestedContextManager] {self.name} 进入异步上下文，准备管理多个上下文...")
        return self

    async def _aexit(self, exc_type, exc_val, exc_tb) -> bool:
        logger.info(f"[AsyncNestedContextManager] {self.name} 退出异步上下文，清理所有资源...")
        for ctx in reversed(self._contexts):
            try:
                if hasattr(ctx, '__aexit__'):
                    await ctx.__aexit__(exc_type, exc_val, exc_tb)
                elif hasattr(ctx, '__exit__'):
                    ctx.__exit__(exc_type, exc_val, exc_tb)
            except Exception as e:
                logger.error(f"[AsyncNestedContextManager] 上下文退出失败: {e}")
        return False

    async def enter_context(self, context_manager: Any) -> Any:
        if hasattr(context_manager, '__aenter__'):
            result = await context_manager.__aenter__()
        else:
            result = context_manager.__enter__()
        self._contexts.append(context_manager)
        return result

    async def enter_async_context(self, context_manager: Any) -> Any:
        return await self.enter_context(context_manager)


class PerformanceMetrics:
    def __init__(self, name: str = "Performance"):
        self.name = name
        self._samples: List[Dict[str, Any]] = []
        self._lock = threading.RLock()
        logger.info(f"[PerformanceMetrics] 创建性能监控器: {name}")

    def record(self, metric_name: str, value: float, unit: str = "s",
               metadata: Optional[Dict[str, Any]] = None):
        with self._lock:
            sample = {
                'name': metric_name,
                'value': value,
                'unit': unit,
                'timestamp': time.perf_counter(),
                'metadata': metadata or {}
            }
            self._samples.append(sample)
            logger.info(f"[PerformanceMetrics] 记录指标: {metric_name} = {value:.6f} {unit}")

    def get_summary(self, metric_name: Optional[str] = None) -> Dict[str, Any]:
        with self._lock:
            if metric_name:
                samples = [s for s in self._samples if s['name'] == metric_name]
            else:
                samples = self._samples

            if not samples:
                return {'count': 0, 'metrics': {}}

            values = [s['value'] for s in samples]
            summary = {
                'count': len(values),
                'min': min(values),
                'max': max(values),
                'avg': sum(values) / len(values),
                'unit': samples[0]['unit']
            }
            return summary

    def log_summary(self, metric_name: Optional[str] = None):
        summary = self.get_summary(metric_name)
        if summary['count'] == 0:
            logger.info(f"[PerformanceMetrics] {self.name} - 无可用指标数据")
            return

        logger.info(f"[PerformanceMetrics] {self.name} - {metric_name or '所有指标'} 统计:")
        logger.info(f"  样本数: {summary['count']}")
        logger.info(f"  最小值: {summary['min']:.6f} {summary['unit']}")
        logger.info(f"  最大值: {summary['max']:.6f} {summary['unit']}")
        logger.info(f"  平均值: {summary['avg']:.6f} {summary['unit']}")

    def clear(self):
        with self._lock:
            self._samples.clear()
            logger.info(f"[PerformanceMetrics] {self.name} - 已清除所有样本")


def format_bytes(size: int) -> str:
    for unit in ['B', 'KB', 'MB', 'GB']:
        if size < 1024:
            return f"{size:.2f} {unit}"
        size /= 1024
    return f"{size:.2f} TB"
